from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ACTIONS = {
    "Student": ("studytime", "absences", "Dalc", "Walc", "health", "freetime", "goout", "higher"),
    "German": ("attr_2", "attr_5", "attr_8", "attr_6", "attr_10"),
    "Spam": tuple(f"f_{i}" for i in (0, 1, 2, 4, 6, 9, 15, 41, 45)),
    "Adult": ("education_num", "hours_per_week", "workclass"),
    "Diabetes": ("BMI", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "GenHlth"),
}
_DIRECTIONS = {
    "Student": (1, -1, -1, -1, 1, -1, -1, 1),
    "German": (-1, -1, -1, 1),
    "Adult": (1, 1),
    "Diabetes": (-1, 1, 1, 1, -1, -1),
}
_PAID = {"Private", "Self-emp-inc", "Self-emp-not-inc", "Federal-gov", "State-gov", "Local-gov"}
_SAVINGS = {"A61": 1, "A62": 2, "A63": 3, "A64": 4, "A65": 2.5}
_CUBE = np.array(list(product((0, 1), repeat=9)), dtype=bool)


def _fit(ds, train, y, test, C):
    n = len(train)
    if (
        not train.columns.equals(test.columns)
        or np.shape(y) != (n,)
        or not np.array_equal(np.unique(y), [0, 1])
    ):
        raise ValueError("Expected aligned features and both training labels")
    df = pd.concat([train, test], ignore_index=True)
    names = ACTIONS[ds]
    cat = names[-1] if ds in ("Adult", "German") else None
    numeric = list(names[:-1] if cat else names)
    mutable = df[numeric].copy()
    static = df.drop(columns=list(names))
    if ds == "Student":
        mutable["higher"] = df.higher.map({"no": 0, "yes": 1})
    if ds == "Adult":
        static = static.drop(columns="education")
    if ds == "German":
        static["savings_unknown"] = (df.attr_6 == "A65").astype(float)
        mutable["attr_6"] = df.attr_6.map(_SAVINGS)
    levels = sorted(train[cat].unique()) if cat else []
    raw = mutable.to_numpy(dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite action coordinate")
    if cat:
        raw = np.column_stack([raw, df[cat].to_numpy()[:, None] == np.array(levels)])
    norm = StandardScaler().fit(raw[:n])
    blocks = [norm.transform(raw)]
    num = static.select_dtypes(include=["number", "bool"])
    if num.shape[1]:
        values = num.fillna(num.iloc[:n].median()).fillna(0).to_numpy(dtype=float)
        blocks.append(StandardScaler().fit(values[:n]).transform(values))
    other = static.drop(columns=num.columns)
    if other.shape[1]:
        enc = OneHotEncoder(handle_unknown="ignore").fit(other.iloc[:n])
        blocks.append(enc.transform(other).toarray())
    features = np.column_stack(blocks)
    model = LogisticRegression(C=C, max_iter=1000, random_state=0).fit(features[:n], y)
    weights = model.coef_[0, : raw.shape[1]] / norm.scale_
    before = model.decision_function(features)
    return df, raw, levels, weights, before, norm.scale_


def proxy_scores(ds, train, y, test, C):
    return _fit(ds, train, y, test, C)[4][len(train) :]


def _distance2(delta, precision):
    return np.einsum("ij,jk,ik->i", delta, precision, delta)


def _mixed(ds, x, need, w, p, lo, hi, levels, edu):
    j = 0 if ds == "Diabetes" else 1
    directions = _DIRECTIONS[ds]
    k = len(directions)
    choices = []
    for t, sign in enumerate(directions):
        opts = [x[t]]
        if t != j:
            if ds == "Adult":
                vals = edu.keys()
            elif ds == "German" and t == 3:
                vals = [] if x[t] == 2.5 else range(1, 5)
            else:
                vals = range(int(lo[t]), int(hi[t]) + 1)
            opts.extend(v for v in vals if lo[t] <= v <= hi[t] and sign * (v - x[t]) > 0)
        choices.append(opts)
    if levels:
        group = levels[x[k:].argmax()] if x[k:].any() else None
        allowed = _PAID if ds == "Adult" and group in _PAID else set()
        if ds == "German" and group == "A101":
            allowed = {"A103"}
        choices.append([-1] + [i for i, v in enumerate(levels) if v in allowed and v != group])
    grid = np.array(list(product(*choices)), dtype=float)
    if levels:
        ids = grid[:, k].astype(int)
        hot = np.broadcast_to(x[k:], (len(grid), len(levels))).copy()
        hot[ids >= 0] = np.eye(len(levels))[ids[ids >= 0]]
        grid = np.column_stack([grid[:, :k], hot])
    delta = grid - x

    best = x
    cost = np.inf
    low, high = (max(lo[j], x[j]), hi[j]) if ds == "Adult" else (lo[j], min(hi[j], x[j]))
    if ds == "German":
        cap = (x[1] * grid[:, 0] - (grid[:, 2] < x[2])) // x[0]
        high = np.minimum(high, cap)
    vertex = x[j] - (delta @ p[:, j]) / p[j, j]
    if w[j]:
        boundary = x[j] + (need - delta @ w) / w[j]
        vertex = np.maximum(vertex, boundary) if w[j] > 0 else np.minimum(vertex, boundary)
    scale = 100 if ds == "Diabetes" else 1
    tick = np.floor(np.clip(vertex, low, high) * scale)

    for v in (x[j], (tick - 1) / scale, tick / scale, (tick + 1) / scale, (tick + 2) / scale):
        delta[:, j] = v - x[j]
        valid = ((v == x[j]) | ((v >= low) & (v <= high))) & (delta @ w >= need)
        if ds == "German":
            valid &= v <= cap
        if valid.any():
            costs = np.where(valid, _distance2(delta, p), np.inf)
            q = costs.argmin()
            if costs[q] < cost:
                cost = costs[q]
                best = grid[q].copy()
                best[j] = v if np.ndim(v) == 0 else v[q]
    return best


def _spam(x, need, w, p, lo, hi, room, scale):
    old = np.rint(100 * x).astype(int)
    limit = int(np.floor(100 * room + 1e-8))
    if old.sum() > limit:
        return x

    outside = np.flatnonzero((x < lo) | (x > hi))
    best, cost = x, np.inf
    q = p * np.outer(scale, scale)
    a = np.vstack([w * scale, -scale])
    b = np.array([need, x.sum() - limit / 100])
    for fixed in product((False, True), repeat=len(outside)):
        frozen = outside[np.array(fixed, dtype=bool)]
        low, high = np.rint(100 * lo).astype(int), np.rint(100 * hi).astype(int)
        low[frozen] = high[frozen] = old[frozen]
        corner = low.copy()
        if corner.sum() > limit:
            continue
        for j in np.argsort(-w):
            if w[j] <= 0:
                break
            corner[j] += min(high[j] - corner[j], limit - corner.sum())
        gain = (corner / 100 - x) @ w
        if gain < need:
            continue

        start = (corner / 100 - x) / scale
        result = minimize(
            lambda z: z @ q @ z,
            start,
            jac=lambda z: 2 * q @ z,
            method="SLSQP",
            bounds=list(zip((low / 100 - x) / scale, (high / 100 - x) / scale, strict=True)),
            constraints={"type": "ineq", "fun": lambda z: a @ z - b, "jac": lambda z: a},
            options={"ftol": 1e-9, "maxiter": 80},
        )
        center = (
            (x + scale * result.x) * 100 if result.success else old + (corner - old) * (need / gain)
        )
        grid = np.clip(np.where(_CUBE, np.ceil(center), np.floor(center)), low, high)
        grid = np.vstack([grid, corner])
        delta = grid / 100 - x
        valid = (grid.sum(1) <= limit) & (delta @ w >= need)
        costs = np.where(valid, _distance2(delta, p), np.inf)
        j = costs.argmin()
        if costs[j] < cost:
            best, cost = grid[j] / 100, costs[j]
    return best


def respond(ds, train, y, test, *, C, target=0.8):
    if not 0 < target <= 1:
        raise ValueError("Expected 0 < target <= 1")
    df, raw, levels, w, before, scale = _fit(ds, train, y, test, C)
    n = len(train)

    cov = np.cov(raw[:n] / scale, rowvar=False, ddof=1)
    if np.linalg.eigvalsh(cov).min() < 1e-8:
        cov += np.eye(len(scale)) * 1e-8
    p = np.linalg.inv(cov) / np.outer(scale, scale)
    p = (p + p.T) / 2
    lo, hi = raw[:n].min(0), raw[:n].max(0)
    candidate = raw.copy()
    edu = {}
    if ds == "Adult":
        pairs = train[["education_num", "education"]].drop_duplicates()
        if pairs.education_num.duplicated().any() or pairs.education.duplicated().any():
            raise ValueError("Conflicting education codes")
        edu = dict(pairs.itertuples(index=False, name=None))
    if ds == "Spam":
        other = [f"f_{i}" for i in range(48) if f"f_{i}" not in ACTIONS[ds]]
        room = 100 - df[other].to_numpy(dtype=float).sum(1)
        if not np.allclose(raw * 100, np.rint(raw * 100), rtol=0, atol=1e-7):
            raise ValueError("Non-grid word frequency")
    rejected = before < 0
    for i in np.flatnonzero(rejected):
        args = (raw[i], -before[i], w, p, lo, hi)
        candidate[i] = (
            _spam(*args, room[i], scale) if ds == "Spam" else _mixed(ds, *args, levels, edu)
        )
    delta = candidate - raw
    distance = np.sqrt(_distance2(delta, p))
    feasible = np.any(delta != 0, axis=1)
    fit = np.sort(distance[:n][feasible[:n]])
    count = min(len(fit), int(np.ceil(target * rejected[:n].sum())))

    lam = float(1 / (fit[count - 1] * (1 + 1e-8))) if count else 1.0
    move = feasible & (lam * distance < 1)
    score = before + delta @ w
    if (
        not np.isfinite(distance).all()
        or (distance[feasible] <= 0).any()
        or (score[feasible] < 0).any()
        or (feasible & ~rejected).any()
    ):
        raise ValueError("Invalid response distance or boundary crossing")
    after = np.where(move, score, before)
    names = ACTIONS[ds]
    numeric = names[:-1] if levels else names
    for j, key in enumerate(numeric):
        changed = move & (delta[:, j] != 0)
        if not changed.any():
            continue
        values = candidate[changed, j]
        if ds == "German" and key == "attr_6":
            values = [f"A6{int(v)}" for v in values]
        elif ds == "Student" and key == "higher":
            values = np.where(values == 1, "yes", "no")
        elif ds == "Spam" or key == "BMI":
            df[key] = df[key].astype(float)
        else:
            values = values.astype(int)
        df.loc[changed, key] = values
        if key == "education_num":
            df.loc[changed, "education"] = [edu[v] for v in values]
    if levels:
        changed = move & (delta[:, len(numeric) :] != 0).any(1)
        df.loc[changed, names[-1]] = np.array(levels)[candidate[changed, len(numeric) :].argmax(1)]
    return dict(
        new=df, before=before, after=after, distance=distance, feasible=feasible, move=move, lam=lam
    )
