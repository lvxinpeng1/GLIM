import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from .attention import ContextBlock


def regression_batch(generator, device, d, batch=64):
    def sample(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    z = nn.functional.normalize(sample(batch, 1, d), dim=-1)
    k = torch.eye(d, device=device) - 2 * z.transpose(1, 2) @ z
    a = sample(batch, d, d) / math.sqrt(d)
    q = sample(batch, 8, d) / math.sqrt(d)
    return q, k, k @ a, q @ a


def pretrain(path, steps=4000, seed=3901, device="cuda"):
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    model = ContextBlock().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    history = []
    for step in range(1, steps + 1):
        q, k, v, target = regression_batch(generator, device, model.d)
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(q, k, v), target)
        loss.backward()
        opt.step()
        schedule.step()
        if step == 1 or step % 500 == 0 or step == steps:
            history.append([step, loss.item()])
            print(f"pretrain {step}/{steps} MSE={loss.item():.7g}", flush=True)
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        q, k, v, target = regression_batch(generator, device, model.d, 512)
        output = model(q, k, v)
        error = ((output - target).square().sum() / target.square().sum()).sqrt().item()
    if not math.isfinite(error):
        raise FloatingPointError("Non-finite pretraining result")
    info = dict(
        seed=seed,
        steps=steps,
        dimension=model.d,
        heads=model.heads,
        normalization="layer",
        batch_size=64,
        train_mse=history,
        validation_relative_rmse=error,
        torch=str(torch.__version__),
    )
    torch.save(model.state_dict(), path)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("validation_relative_rmse", error, flush=True)


def batch(generator, lengths, index, size=48, d=22, device="cuda"):
    n = lengths[index % len(lengths)]

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    if n < d:
        raise ValueError("The number of examples must be at least the feature dimension")
    keys = torch.eye(n, d, device=device).expand(size, -1, -1)
    if n > d:
        row = torch.arange(n, device=device, dtype=torch.float64)[:, None] + 0.5
        col = torch.arange(d, device=device, dtype=torch.float64)[None, :]
        basis = (math.sqrt(2 / n) * torch.cos(math.pi * row * col / n)).float()
        basis[:, 0] = 1 / math.sqrt(n)
        keys = basis.expand(size, -1, -1)
    for _ in range(3):
        vec = torch.nn.functional.normalize(normal(size, n, 1), dim=1)
        keys = keys - 2 * vec @ (vec.transpose(1, 2) @ keys)
    keys = keys * math.sqrt(n / d)
    query = normal(size, 8, d) / math.sqrt(d)
    if (index // len(lengths)) % 2:
        query[:, :4] = torch.nn.functional.one_hot(
            torch.randint(d, (size, 4), generator=generator, device=device), d
        ).float()
    amplitudes = torch.exp(torch.linspace(-1.5, 0.5, size, device=device))[:, None, None]
    query = query * amplitudes
    mapping = normal(size, d, d) / math.sqrt(d)
    if (index // len(lengths)) % 3 == 2:
        mapping[:, :, 1:] = 0
    return query, keys, keys @ mapping, query @ mapping


def relative_error(block, data):
    q, k, v, target = data
    residual = block(q, k, v) - target
    return (residual.square().sum((1, 2)) / target.square().sum((1, 2)).clamp_min(1e-10)).mean()


def refine(source, destination, steps=6000, seed=5963, device="cuda"):
    normalization = "rms"
    if destination.exists() or destination.with_suffix(".json").exists() or steps <= 0:
        raise ValueError("Use a new checkpoint path and a positive step count")
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    valgen = torch.Generator(device=device).manual_seed(seed + 1)
    model = ContextBlock(normalization=normalization).to(device)
    model.load_state_dict(torch.load(source, map_location=device, weights_only=True))
    lengths = (22, 128, 512)

    held = [batch(valgen, (22, 64, 256), j, size=96, device=device) for j in range(6)]

    @torch.no_grad()
    def evaluate():
        return [float(relative_error(model, examples).sqrt()) for examples in held]

    meta = dict(
        parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        seed=seed,
        steps=steps,
        normalization=normalization,
        lengths=list(lengths),
        held_lengths=[22, 64, 256] * 2,
        torch=str(torch.__version__),
        initial_relative_rmse=evaluate(),
        training=[],
    )
    print("initial_relative_rmse", meta["initial_relative_rmse"], flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    for i in range(steps):
        examples = batch(gen, lengths, i, device=device)
        loss = relative_error(model, examples)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if (i + 1) % 500 == 0 or i + 1 == steps:
            meta["training"].append([i + 1, float(loss.detach().sqrt())])
            print(i + 1, meta["training"][-1][1], flush=True)
    model.eval().requires_grad_(False)
    meta["final_relative_rmse"] = evaluate()
    print("final_relative_rmse", meta["final_relative_rmse"], flush=True)
    torch.save(model.state_dict(), destination)
    destination.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def fit(output_dir, device):
    output_dir.mkdir(parents=True, exist_ok=True)
    source = output_dir / "context_block.pt"
    target = output_dir / "rms.pt"
    if any(p.exists() or p.with_suffix(".json").exists() for p in (source, target)):
        raise FileExistsError("Choose a directory without existing training outputs")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    pretrain(source, device=device)
    refine(source, target, device=device)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/alignment"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    print(fit(args.output_dir, "cpu" if args.cpu else "cuda"))


if __name__ == "__main__":
    main()
