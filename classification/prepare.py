import math

import numpy as np
import pandas as pd

from . import joint_response, response
from .client import ARMS, check, digest, read, save
from .data import SEEDS, load, splits
from .prompts import prefix, queries, render

C_GRID = {
    "Student": (0.001, 0.01, 0.1, 1.0),
    "German": (0.01, 0.1, 1.0, 10.0),
    "Spam": (0.003, 0.03, 0.3, 3.0),
    "Adult": (0.001, 0.01, 0.1, 1.0),
    "Diabetes": (0.003, 0.03, 0.3, 3.0),
    "Credit": (0.001, 0.01, 0.1, 1.0),
    "PhiUSIIL": (0.001, 0.01, 0.1, 1.0),
    "CISFraud": (0.003, 0.03, 0.3, 3.0),
}
TARGET = 0.8
DEMO_COUNT = {ds: 100 if ds == "CISFraud" else 50 for ds in C_GRID}


def select_demos(ds, labels):
    rng = np.random.default_rng(18071)
    per_class = DEMO_COUNT[ds] // 2
    classes = [np.flatnonzero(labels == label) for label in (0, 1)]
    check(min(map(len, classes)) >= per_class, "Insufficient training examples")
    return rng.permutation(np.concatenate([rng.permutation(idx)[:per_class] for idx in classes]))


def select_c(solver, ds, df, y, fit, val):
    train = df.iloc[fit].reset_index(drop=True)
    valid = df.iloc[val].reset_index(drop=True)

    def score(c):
        raw = solver.proxy_scores(ds, train, y[fit], valid, c)
        return int(np.count_nonzero((raw >= 0) == y[val]))

    return max(C_GRID[ds], key=score)


def validate(solver, ds, train, test, z, ids):
    n = len(train)
    old = pd.concat([train, test], ignore_index=True)
    new = z["new"]
    reject = z["before"] < 0
    move = z["move"]
    eligible = z["feasible"]
    price = z["distance"] * z["lam"]
    mutable = list(solver.ACTIONS[ds])
    if ds == "Adult":
        mutable.append("education")
    changed = ~(old.eq(new) | (old.isna() & new.isna())).all(axis=1).to_numpy()
    check(np.array_equal(changed, move), "Movement mismatch")
    check(old.drop(columns=mutable).equals(new.drop(columns=mutable)), "Immutable feature changed")
    check(
        np.array_equal(move, eligible & (price < 1))
        and not (move & ~reject).any()
        and not (z["after"][move] < 0).any(),
        "Invalid response",
    )
    check(
        move[:n].sum() >= min(eligible[:n].sum(), math.ceil(TARGET * reject[:n].sum())),
        "Incomplete response",
    )
    if ds == "CISFraud":
        check(
            new.transaction_amt.between(0.5 * old.transaction_amt, 1.5 * old.transaction_amt).all(),
            "Invalid transaction range",
        )
        for k in ["device_type", "purchaser_email_domain", "recipient_email_domain"]:
            check(old[k].eq("__MISSING__").equals(new[k].eq("__MISSING__")), "Missing mask changed")
    query_rows = render(ds, new.iloc[n:])
    collisions = {}
    for arm, examples in (("unaware", train), ("aware", new)):
        demo_rows = set(render(ds, examples.iloc[ids]))
        collisions[arm] = sum(row in demo_rows for row in query_rows)
    return collisions


def prepare_batch(ds, repeat, seed, batch, df, y, data_hash, tr, te, fit, val, root):
    total = len(tr) + len(te)
    check(
        not np.intersect1d(tr, te).size
        and len(tr) == 2 * round(0.8 * (total // 2))
        and 2 * y[tr].sum() == len(tr)
        and 2 * y[te].sum() == len(te),
        "Invalid split",
    )
    solver = joint_response if ds in joint_response.ACTIONS else response
    ids = select_demos(ds, y[tr])
    check(
        len(ids) == len(set(ids)) == DEMO_COUNT[ds] and y[tr[ids]].sum() * 2 == len(ids),
        "Invalid demonstrations",
    )
    c = select_c(solver, ds, df, y, fit, val)
    train, test = (df.iloc[idx].reset_index(drop=True) for idx in (tr, te))
    z = solver.respond(ds, train, y[tr], test, C=c, target=TARGET)
    feature_collisions = validate(solver, ds, train, test, z, ids)
    headers = {
        arm: prefix(
            ds,
            train if arm == "unaware" else z["new"].iloc[: len(tr)],
            z["before" if arm == "unaware" else "after"][: len(tr)],
            ids,
            y[tr],
            arm,
        )
        for arm in ARMS
    }
    test_start = len(tr)
    prompts = queries(ds, z["new"].iloc[test_start:], z["after"][test_start:])
    check(len(prompts) == len(te) and all(" y=" not in q for q in prompts), "Invalid test inputs")
    plan = dict(prefix=headers, queries=prompts)
    meta = dict(
        dataset=ds,
        seed=seed,
        repeat=repeat,
        batch=batch,
        C=c,
        lam=float(z["lam"]),
        train_ids=tr.tolist(),
        demo_ids=tr[ids].tolist(),
        demo_y=y[tr[ids]].tolist(),
        test_ids=te.tolist(),
        truth=y[te].tolist(),
        moved=z["move"][test_start:].tolist(),
        rejected=(z["before"][test_start:] < 0).tolist(),
        plan_hash=digest(plan),
        data_hash=data_hash,
        feature_collisions=feature_collisions,
    )
    path = root / ds / f"r{repeat}_b{batch}"
    path.mkdir(parents=True, exist_ok=True)
    if (path / "meta.json").is_file():
        check(read(path / "meta.json") == meta, "Existing run uses different settings or inputs")
    save(path / "meta.json", meta)
    save(path / "plan.json", plan)
    return dict(
        dataset=ds, repeat=repeat, seed=seed, batch=batch, test=len(te), meta_hash=digest(meta)
    )


def prepare_dataset(ds, data_dir, root):
    df, y, groups, h = load(ds, data_dir)
    tasks = []
    for repeat, seed in enumerate(SEEDS, 1):
        for batch, batches, tr, te, fit, val in splits(ds, y, seed, groups):
            job = prepare_batch(ds, repeat, seed, batch, df, y, h, tr, te, fit, val, root)
            tasks.append(dict(job, batches=batches))
            print(ds, repeat, batch, len(tr), len(te), flush=True)
    return tasks
