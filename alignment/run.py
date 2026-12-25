import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .attention import ContextBlock
from .pretrain import fit

DATA = Path("data/diabetes_binary_health_indicators_BRFSS2015.csv")
SEEDS = (684, 386, 457, 585, 344)
SIZES = {"small": (5000, 128), "large": (20000, 512)}
METRICS = [
    "inner_cosine",
    "inner_l2",
    "gd_mean_shift",
    "icl_mean_shift",
    "gd_kl",
    "icl_kl",
    "outer_cosine",
    "outer_l2",
    "gd_loss",
    "icl_loss",
]


def read_data(path):
    frame = pd.read_csv(path)
    y = frame.pop("Diabetes_binary").to_numpy(np.float64)
    x = frame.to_numpy(np.float64)
    if x.shape[1] != 21 or not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected 21 finite BRFSS2015 features and binary labels.")
    return x, y


def sample(data, n, c, seed, device):
    x, y = data
    if n + c > len(y):
        raise ValueError("Insufficient distinct records for context and queries")
    ids = np.random.default_rng(seed).permutation(len(y))[: n + c]
    ctx = x[ids[:c]]
    sd = ctx.std(0)
    z = (x[ids] - ctx.mean(0)) / np.where(sd < 1e-8, 1.0, sd) / math.sqrt(x.shape[1])
    return torch.as_tensor(z, device=device), torch.as_tensor(y[ids], device=device)


def problem(d, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn(d, generator=g, device=device, dtype=torch.float64) / math.sqrt(d)
    m = torch.randn(d, d, generator=g, device=device, dtype=torch.float64) / math.sqrt(d)
    cost = m.T @ m + 0.5 * torch.eye(d, device=device, dtype=torch.float64)
    return w, cost


def initial_offsets(ctx, seed, inner_l2):
    rng = torch.Generator(device=ctx.device).manual_seed(1000003 + seed)
    a, b = torch.randn(2, ctx.shape[1], dtype=ctx.dtype, device=ctx.device, generator=rng)
    return a * (inner_l2 / a.norm()), b / math.sqrt(ctx.shape[1])


def inner_prompt(w, cost, lam):
    k = torch.eye(w.numel() + 1, device=w.device, dtype=w.dtype)
    v = torch.cat((-2 * lam * cost, w[:, None]), dim=1).T
    return k, v


def linear_read(q, k, v):
    return q @ (k.T @ v)


def distribution(z, ref):
    delta = z.mean(0) - ref.mean(0)
    vz = z.var(0, unbiased=False).clamp_min(1e-6)
    vr = ref.var(0, unbiased=False).clamp_min(1e-6)
    ratio = vz / vr
    kl = 0.5 * (ratio - 1 - ratio.log() + delta.square() / vr).sum()
    return delta.norm(), kl


def similarity(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    norm_a, norm_b = a.norm(dim=1, keepdim=True), b.norm(dim=1, keepdim=True)
    dist2 = (a / norm_a.clamp_min(1e-30) - b / norm_b.clamp_min(1e-30)).square().sum(1)
    cos = torch.where((norm_a * norm_b).flatten() > 0, 1 - 0.5 * dist2, 0.0).mean()
    return cos.clamp(-1, 1), (a - b).norm(dim=1).mean()


def measure(query, gd, icl, outer_gd, outer_icl, truth):
    a, b = query + gd, query + icl
    mg, kg = distribution(a, query)
    mi, ki = distribution(b, query)
    return torch.stack(
        (
            *similarity(a, b),
            mg,
            mi,
            kg,
            ki,
            *similarity(outer_gd, outer_icl),
            F.binary_cross_entropy_with_logits(outer_gd, truth),
            F.binary_cross_entropy_with_logits(outer_icl, truth),
        )
    )


@torch.inference_mode()
def trial(
    x,
    labels,
    c,
    w0,
    cost,
    block,
    steps,
    eta,
    outer_eta,
    lam,
    interval,
    *,
    outer_value_scale=1.0,
    offset=None,
    inner_value_scale=1.0,
):
    d = w0.numel()
    k, v = inner_prompt(w0, cost, lam)

    gd = torch.zeros_like(w0)
    icl = torch.zeros_like(w0)

    optimum = torch.linalg.solve(2 * lam * cost, w0)
    after = x + optimum
    ctx, train_y = after[:c], labels[:c]
    w = w0.clone()
    scores = after @ w0
    if block is not None:
        offset_seed, inner_l2 = offset
        icl, initial_classifier = initial_offsets(ctx, offset_seed, inner_l2)
        scores = after @ initial_classifier
        icl_start, scores_start = icl, scores[c:]
        outer_weights = block.weights(F.pad(after.float(), (0, 1)), F.pad(ctx.float(), (0, 1)))
        inner_values = F.pad(v.float(), (0, 1))
        if inner_value_scale != 1.0:
            inner_values = inner_values * inner_value_scale
    records, checks, recorded_steps = [], [], []
    for t in range(steps + 1):
        if t:
            gd = gd + eta * (w0 - 2 * lam * (cost @ gd))
            w = w - outer_eta * (ctx.T @ ((ctx @ w).sigmoid() - train_y)) / c

            q = F.pad(icl, (0, 1), value=1.0).unsqueeze(0)
            feedback = (train_y - scores[:c].sigmoid()).unsqueeze(1)
            if block is None:
                di = linear_read(q, k, v)[0]
                ds = linear_read(after, ctx, feedback)[:, 0] / c
            else:
                di = block(q.float(), k.float(), inner_values)[0, :d].double()
                if inner_value_scale != 1.0:
                    di = di / inner_value_scale
                values = F.pad(feedback.float(), (0, d))

                ds = block.read(outer_weights, values * outer_value_scale)[:, 0].double() / (
                    (d + 1) * outer_value_scale
                )
            icl = icl + eta * di
            scores = scores + outer_eta * ds
        if t == 1 or t % interval == 0 or t == steps:
            recorded_steps.append(t)
            sg = after[c:] @ w
            records.append(measure(x[c:], gd, icl, sg, scores[c:], labels[c:]))
            if t:
                sg0 = after[c:] @ w0
                di_total = icl if offset is None else icl - icl_start
                ds_total = scores[c:] - (sg0 if offset is None else scores_start)
                checks.append(
                    torch.stack(
                        (
                            similarity(gd, di_total)[0],
                            similarity(sg - sg0, ds_total)[0],
                            (gd - optimum).norm(),
                            (icl - optimum).norm(),
                        )
                    )
                )
    raw = torch.stack(records).cpu().numpy()
    aux = torch.stack(checks).cpu().numpy()
    if not (np.isfinite(raw).all() and np.isfinite(aux).all()):
        raise FloatingPointError("Non-finite trajectory")
    if offset is not None:
        if not np.isclose(raw[0, 1], inner_l2, rtol=0, atol=1e-11) or raw[0, 7] <= 0:
            raise ValueError("Incorrect initial separation")
    elif not np.allclose(
        raw[0], [1, 0, 0, 0, 0, 0, 1, 0, raw[0, 8], raw[0, 8]], rtol=0, atol=1e-11
    ):
        raise ValueError("Paths did not start at the same state")
    if block is None and np.max(raw[:, [1, 7]]) > 1e-8:
        raise ArithmeticError("Analytical construction failed the float64 tolerance")
    frame = pd.DataFrame(raw, columns=METRICS)
    frame.insert(0, "step", recorded_steps)
    extra = pd.DataFrame(
        aux,
        columns=[
            "inner_displacement_cosine",
            "outer_displacement_cosine",
            "gd_distance_to_optimum",
            "icl_distance_to_optimum",
        ],
    )
    extra.insert(0, "step", recorded_steps[1:])
    return frame, extra


def check_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    meta = path.with_suffix(".json")
    if meta.is_file():
        settings = json.loads(meta.read_text(encoding="utf-8-sig"))
        if settings.get("normalization") != "rms":
            raise ValueError("Standard attention requires the refined RMSNorm checkpoint")


def run(args):
    device = torch.device("cpu" if args.cpu else "cuda:0")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    data = read_data(args.data)
    root = args.output_dir
    branches = ("linear", "standard") if args.branch == "both" else (args.branch,)
    if args.checkpoint is not None:
        check_checkpoint(args.checkpoint)
    root.mkdir(exist_ok=False, parents=True)
    checkpoint = None
    model = None
    if "standard" in branches:
        checkpoint = args.checkpoint or fit(root / "checkpoints", device)
        model = ContextBlock(normalization="rms").to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval().requires_grad_(False)
    settings = {
        "linear": dict(
            eta=1e-4, lam=1.0, outer_eta=1e-4, inner_value_scale=1.0, outer_value_scale=1.0
        ),
        "standard": dict(
            eta=1e-4, lam=12.0, outer_eta=0.08, inner_value_scale=0.05, outer_value_scale=0.05
        ),
    }
    starts = {"small": 2.35, "large": 2.50}
    cfg = dict(
        steps=args.steps,
        interval=args.interval,
        seeds=SEEDS,
        sizes=SIZES,
        torch=str(torch.__version__),
        device=device.type,
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        settings={k: settings[k] for k in branches},
    )
    if checkpoint is not None:
        cfg.update(
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            independent_start=starts,
            normalization="rms",
            shared_layers=True,
        )
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    completed = 0
    expected = len(branches) * len(SEEDS) * len(SIZES)

    def status(complete=False):
        payload = dict(
            complete=complete,
            completed=completed,
            expected=expected,
        )
        (root / "status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    status()
    for size, (n, c) in SIZES.items():
        for seed in SEEDS:
            x, y = sample(data, n, c, seed, device)
            w, cost = problem(x.shape[1], seed, device)
            for att in branches:
                block = model if att == "standard" else None
                offset = (seed, starts[size]) if att == "standard" else None
                raw, extra = trial(
                    x,
                    y,
                    c,
                    w,
                    cost,
                    block,
                    steps=args.steps,
                    interval=args.interval,
                    offset=offset,
                    **settings[att],
                )
                for name, frame in [("trajectory_raw.csv", raw), ("displacements.csv", extra)]:
                    result = frame.assign(attention=att, size=size, seed=seed, queries=n, context=c)
                    result.to_csv(root / name, mode="a", header=completed == 0, index=False)
                completed += 1
                status()
                print(f"{completed}/{expected} {att} {size} {seed}", flush=True)
    from .report import report

    report(root)
    status(complete=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=("both", "linear", "standard"), default="both")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, default=Path("results/alignment"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.interval) < 1:
        parser.error("Steps and interval must be positive")
    if args.branch == "linear" and args.checkpoint is not None:
        parser.error("A checkpoint is only used for standard attention")
    run(args)


if __name__ == "__main__":
    main()
