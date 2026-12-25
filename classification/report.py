import csv
from collections import defaultdict
from statistics import mean, stdev

from .client import ARMS, check, digest, read
from .inference import batch_path
from .prepare import DEMO_COUNT


def score(y, unaware, aware):
    n = len(y)
    check(n == len(unaware) == len(aware) and n == 2 * sum(y), "Unbalanced evaluation")
    u = [p == t for p, t in zip(unaware, y, strict=True)]
    a = [p == t for p, t in zip(aware, y, strict=True)]
    return dict(
        test_n=n,
        unaware_correct=sum(u),
        aware_correct=sum(a),
        unaware_only=sum(x and not z for x, z in zip(u, a, strict=True)),
        aware_only=sum(z and not x for x, z in zip(u, a, strict=True)),
        unaware_pct=100 * sum(u) / n,
        aware_pct=100 * sum(a) / n,
        delta_pp=100 * (sum(a) - sum(u)) / n,
    )


def validate(path, job):
    record = read(path / "result.json")
    meta = read(path / "meta.json")
    check(
        digest(meta) == job["meta_hash"] and all(record[k] == v for k, v in meta.items()),
        "Result mismatch",
    )
    check(all(record[k] == job[k] for k in ("dataset", "repeat", "seed", "batch")), "Job mismatch")
    check(
        isinstance(record.get("backend"), str)
        and len(record["backend"]) == 64
        and digest(read(path / "plan.json")) == meta["plan_hash"],
        "Request mismatch",
    )
    n = job["test"]
    demos = DEMO_COUNT[job["dataset"]]
    for key, length in (("demo_y", demos), ("truth", n), ("unaware", n), ("aware", n)):
        values = record[key]
        check(
            len(values) == length and all(type(v) is int and v in (0, 1) for v in values),
            "Invalid prediction or label",
        )
    train = set(record["train_ids"])
    test = set(record["test_ids"])
    check(
        len(test) == n and len(train) == len(record["train_ids"]) and train.isdisjoint(test),
        "Train/test overlap",
    )
    check(len(train) == 2 * round(0.8 * ((len(train) + n) // 2)), "Test set is incomplete")
    check(
        n == len(record["moved"]) == len(record["rejected"])
        and all(
            not changed or rejected
            for changed, rejected in zip(record["moved"], record["rejected"], strict=True)
        ),
        "Invalid response flags",
    )
    check(
        len(set(record["demo_ids"])) == demos == len(record["demo_ids"])
        and set(record["demo_ids"]) <= train
        and sum(record["demo_y"]) * 2 == demos,
        "Invalid demonstrations",
    )
    return record


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(root, jobs):
    groups = defaultdict(list)
    for job in jobs:
        groups[job["dataset"], job["repeat"], job["seed"]].append(job)
    repeats = []
    totals = defaultdict(list)
    backends = set()
    sources = {}
    for (ds, repeat, seed), parts in groups.items():
        seen = set()
        inputs = {k: [] for k in ("truth", *ARMS)}
        for job in parts:
            record = validate(batch_path(root, job), job)
            backends.add(record["backend"])
            check(len(backends) == 1, "Different models or request settings in the same report")
            check(
                sources.setdefault(ds, record["data_hash"]) == record["data_hash"],
                "Dataset changed",
            )
            rows = set(record["train_ids"]) | set(record["test_ids"])
            check(not seen.intersection(rows), "Repeated rows within a split")
            seen.update(rows)
            for k in inputs:
                inputs[k].extend(record[k])
        check(len(inputs["truth"]) == 2 * round(0.2 * (len(seen) // 2)), "Incorrect test size")
        result = score(*inputs.values())
        repeats.append(dict(dataset=ds, repeat=repeat, seed=seed, **result))
        totals[ds].append(result)
    summary = []
    for ds, rows in totals.items():
        item = dict(
            dataset=ds,
            examples=DEMO_COUNT[ds],
            repeats=len(rows),
            test_n=sum(r["test_n"] for r in rows),
        )
        for key in ("unaware_pct", "aware_pct", "delta_pp"):
            values = [r[key] for r in rows]
            item[key] = mean(values)
            item[key + "_sd"] = stdev(values) if len(values) > 1 else None
        print(ds, item["unaware_pct"], item["aware_pct"], item["delta_pp"])
        summary.append(item)
    write_csv(root / "repeats.csv", repeats)
    write_csv(root / "summary.csv", summary)
