import argparse
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

ATTENTION = ("linear", "standard")
SIZES = ("small", "large")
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
BLUE, ORANGE = (22 / 255, 93 / 255, 145 / 255), (182 / 255, 75 / 255, 19 / 255)


def summarize(path):
    data = pd.read_csv(path, float_precision="round_trip")
    meta = ["step", "seed", "queries", "context"]
    keys = ["attention", "size"]
    missing = set(keys + meta + METRICS) - set(data)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    values = data[meta + METRICS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite trajectory value or index")
    if (values[:, :4] % 1).any() or (values[:, :4] < 0).any() or (values[:, 2:4] == 0).any():
        raise ValueError("Invalid step, seed, query count or context size")
    present = set(data.attention)
    if (
        not present
        or not present.issubset(ATTENTION)
        or set(zip(data.attention, data["size"], strict=True)) != set(product(present, SIZES))
    ):
        raise ValueError("Each selected attention branch requires both small and large scales")
    if data.duplicated(keys + ["seed", "step"]).any():
        raise ValueError("Duplicate seed and step in a trajectory")
    if (data.groupby(keys).seed.nunique() != 5).any():
        raise ValueError("Each attention/size group must contain five seeds")
    if (data.groupby("size")[["queries", "context"]].nunique() != 1).any().any():
        raise ValueError("Inconsistent query or context counts within a size")
    steps = data.step.nunique()
    if steps < 2 or (data.groupby(keys + ["seed"]).size() != steps).any():
        raise ValueError("Every seed must have the same complete step grid")

    centered = [m for m in ("inner_cosine", "outer_cosine") if data[m].min() > 0.5]
    data[centered] = data[centered] - 1
    grouped = data.groupby(keys + ["queries", "context", "step"])[METRICS]
    stats = grouped.agg(["mean", "std"])
    for metric in centered:
        stats[metric, "mean"] += 1
    if not np.isfinite(stats.to_numpy()).all():
        raise ValueError("Non-finite summary statistics")
    stats.columns = ["_".join(col) for col in stats.columns]
    stats["n_seeds"] = grouped.size()
    return stats.reset_index()


def cosine_tick(delta, _):
    if delta == 0:
        return "1"
    mantissa, exponent = f"{abs(delta):.3e}".split("e")
    sign = "+" if delta > 0 else "-"
    return rf"$1{sign}{float(mantissa):g}\times10^{{{int(exponent)}}}$"


def curve(ax, data, metric, label, color, dashed=False):
    x = data["step"].to_numpy()
    y = data[metric + "_mean"].to_numpy()
    sd = data[metric + "_std"].to_numpy()
    if metric.endswith("_cosine") and 0 < np.max(np.abs(y - 1) + sd) < 1e-3:
        y = y - 1
        ax.yaxis.set_major_formatter(FuncFormatter(cosine_tick))
    ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15, linewidth=0)

    (line,) = ax.plot(
        x,
        y,
        color=color,
        label=label,
        linewidth=1.8,
        marker="o" if metric.startswith("icl_") else None,
        markersize=4,
        markerfacecolor="white",
        markevery=max(1, len(x) // 12),
        linestyle=(0, (4, 3)) if dashed else "-",
    )
    return line


def style_axis(ax, label, color=(36 / 255, 43 / 255, 50 / 255)):
    ax.set_ylabel(label, color=color)
    ax.tick_params(axis="y", colors=color)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if not isinstance(ax.yaxis.get_major_formatter(), FuncFormatter):
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)

    if ax.dataLim.ymin == ax.dataLim.ymax:
        ax.set_yticks([ax.dataLim.ymin])
    ax.margins(x=0.015, y=0.09)


def figure(stats, kind, output, nonlinear_label="Standard attention"):
    groups = {key: block for key, block in stats.groupby(["attention", "size"])}
    branches = [a for a in ATTENTION if a in set(stats.attention)]
    n = len(branches)
    fig, axes = plt.subplots(n, 2, figsize=(11, 6.7 if n == 2 else 4.2), sharex=True, squeeze=False)
    for i, (ax, (attention, size)) in enumerate(
        zip(axes.flat, product(branches, SIZES), strict=True)
    ):
        data = groups[attention, size]
        branch = "Linear attention" if attention == "linear" else nonlinear_label
        title = f"({chr(97+i)})  {branch}"
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="x", color=(227 / 255, 231 / 255, 234 / 255), linewidth=0.7)
        if kind == "inner_distribution":
            field, ylabel = (
                ("mean_shift", "Mean shift") if i % 2 == 0 else ("kl", "KL divergence (nats)")
            )
            handles = []
            for scale, color in zip(SIZES, (BLUE, ORANGE), strict=True):
                for method in ("gd", "icl"):
                    handles.append(
                        curve(
                            ax,
                            groups[attention, scale],
                            f"{method}_{field}",
                            f"{method.upper()}, {scale}",
                            color,
                            method == "icl",
                        )
                    )
            style_axis(ax, ylabel)
        elif kind == "outer_loss":
            handles = [
                curve(ax, data, "gd_loss", "Gradient descent", BLUE),
                curve(ax, data, "icl_loss", "In-context learning", ORANGE, True),
            ]
            style_axis(ax, "Binary cross-entropy (nats)")
        else:
            stage = kind.split("_")[0]
            right = ax.twinx()
            handles = [
                curve(ax, data, f"{stage}_cosine", "Cosine similarity (left)", BLUE),
                curve(right, data, f"{stage}_l2", r"$L_2$ distance (right)", ORANGE, True),
            ]
            style_axis(ax, "Cosine similarity", BLUE)
            style_axis(right, r"$L_2$ distance", ORANGE)
        if kind != "inner_distribution":
            title += f", {size}"
        ax.set_title(title, y=1.09 if kind.endswith("trajectory") else 1.02, pad=4)

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        title=f"{kind.replace('_', ' ').capitalize()}   ·   Mean ± 1 SD across five seeds",
        handlelength=3,
    )
    fig.text(0.5, 0.02, "Gradient steps / attention layers", ha="center")
    fig.tight_layout(rect=(0, 0.045, 1, 0.905 if n == 2 else 0.83), w_pad=1.8, h_pad=1.8)
    for ext in (".pdf", ".png"):
        fig.savefig(output.with_suffix(ext), dpi=300)
    plt.close(fig)


def report(root):
    stats = summarize(root / "trajectory_raw.csv")
    stats.to_csv(root / "alignment_summary.csv", index=False)
    kinds = ("inner_trajectory", "inner_distribution", "outer_trajectory", "outer_loss")
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.7,
            "axes.titlesize": 12,
            "axes.edgecolor": (86 / 255, 97 / 255, 107 / 255),
        }
    ):
        for number, kind in enumerate(kinds, 2):
            figure(stats, kind, root / f"fig6_{number}_{kind}", "Softmax + RMSNorm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("results/alignment"))
    report(parser.parse_args().run)
