import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .client import PORTS, check, read, save
from .data import SEEDS
from .inference import evaluate
from .prepare import C_GRID, prepare_dataset
from .report import report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prepare", "evaluate", "report", "all"), default="all")
    parser.add_argument("--datasets", nargs="+", choices=tuple(C_GRID))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/classification"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ports", type=int, nargs="+", default=PORTS)
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected at least one worker")
    if len(set(args.ports)) != len(args.ports) or not all(1 <= p <= 65535 for p in args.ports):
        parser.error("Expected distinct ports between 1 and 65535")
    if args.datasets and len(args.datasets) != len(set(args.datasets)):
        parser.error("Duplicate dataset")
    root = args.output_dir.resolve()
    schedule = root / "schedule.json"
    if args.stage in ("prepare", "all"):
        datasets = args.datasets or list(C_GRID)
        data_dir = args.data_dir.resolve(strict=True)
        root.mkdir(exist_ok=True, parents=True)
        if schedule.exists():
            previous = read(schedule)
            check(
                set(datasets) == {job["dataset"] for job in previous},
                "Different dataset selection in output directory",
            )
        with ProcessPoolExecutor(min(args.workers, len(datasets))) as pool:
            tasks = [pool.submit(prepare_dataset, ds, data_dir, root) for ds in datasets]
            jobs = [job for task in tasks for job in task.result()]
        save(schedule, jobs)
    jobs = [j for j in read(schedule) if not args.datasets or j["dataset"] in args.datasets]
    requested = args.datasets or list(dict.fromkeys(j["dataset"] for j in jobs))
    check(requested and set(requested) <= set(C_GRID), "Unknown dataset")
    expected = {(ds, r, seed) for ds in requested for r, seed in enumerate(SEEDS, 1)}
    by_repeat = {}
    for job in jobs:
        key = job["dataset"], job["repeat"], job["seed"]
        by_repeat.setdefault(key, []).append(job)
    check(set(by_repeat) == expected, "Missing repeats")
    for group in by_repeat.values():
        check(
            all(j["batches"] == len(group) for j in group)
            and sorted(j["batch"] for j in group) == list(range(1, len(group) + 1)),
            "Incomplete batch sequence",
        )
    if args.stage in ("evaluate", "all"):
        evaluate(root, jobs, args.ports, args.model)
    if args.stage in ("report", "all"):
        report(root, jobs)


if __name__ == "__main__":
    main()
