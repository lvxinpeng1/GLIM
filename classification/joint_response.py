import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FIRST = {
    "Credit": ["LIMIT_BAL", "PAY_0"],
    "CISFraud": ["transaction_amt"],
    "PhiUSIIL": ["URLLength", "NoOfSubDomain"],
}
CORE = ["hour_of_day", "day_of_week", "transaction_amt", "device_type"]
MAIL = ["purchaser_email_domain", "recipient_email_domain"]
CYCLES = ["PAY_0", "PAY_2", "PAY_3"]
ACTIONS = {
    "Credit": CYCLES + [f"{c}{i}" for c in ("BILL_AMT", "PAY_AMT") for i in [1, 2, 3]],
    "CISFraud": CORE + ["product_cd"] + MAIL,
    "PhiUSIIL": (
        "LineOfCode LargestLineLength HasFavicon Robots "
        "IsResponsive NoOfURLRedirect NoOfSelfRedirect HasDescription NoOfPopup NoOfiFrame "
        "HasExternalFormSubmit HasSocialNet HasSubmitButton HasHiddenFields HasPasswordField "
        "HasCopyrightInfo NoOfImage NoOfCSS NoOfJS NoOfSelfRef NoOfExternalRef"
    ).split(),
}


class Proxy:
    def __init__(self, ds, train, y, C):
        self.columns = train.columns.copy()
        self.leading = NUMERIC_FIRST[ds]
        static = train.drop(columns=self.leading)
        self.numbers = list(static.select_dtypes(include=["number", "bool"]))
        self.other = [k for k in static if k not in self.numbers]
        self.medians = static[self.numbers].median().fillna(0)
        if self.other:
            self.enc = OneHotEncoder(handle_unknown="ignore").fit(train[self.other])
        self.norm = StandardScaler().fit(self.numeric(train))
        self.model = LogisticRegression(C=C, max_iter=1000, random_state=0).fit(
            self.matrix(train), y
        )

    def numeric(self, frame):
        raw = frame[self.leading].to_numpy(dtype=float)
        if not np.isfinite(raw).all():
            raise ValueError("Missing proxy inputs")
        values = frame[self.numbers].astype(float).fillna(self.medians).to_numpy()
        return np.column_stack([raw, values])

    def matrix(self, frame):
        if not frame.columns.equals(self.columns):
            raise ValueError("Feature columns changed")
        x = self.norm.transform(self.numeric(frame))
        if not self.other:
            return x
        return sparse.hstack([x, self.enc.transform(frame[self.other])], format="csr")

    def scores(self, frame):
        return self.model.decision_function(self.matrix(frame))


def proxy_scores(ds, train, y, test, C):
    return Proxy(ds, train, y, C).scores(test)


def _price(before, distance, target):
    if not 0 < target <= 1:
        raise ValueError("Expected 0 < target <= 1")
    feasible = np.sort(distance[distance > 0])
    count = min(len(feasible), int(np.ceil(target * np.count_nonzero(before < 0))))

    return float(1 / (feasible[count - 1] * (1 + 1e-8))) if count else 1.0


def encode(df, n, *, names=False):
    a = df.copy()
    for k in a.select_dtypes(exclude=["number", "bool"]):
        levels = list(a[k].iloc[:n].unique())
        a[k] = pd.Categorical(a[k], categories=levels)
    x = pd.get_dummies(a, dtype=float, dummy_na=True)
    return x.columns if names else x.to_numpy(dtype=float)


def metric(x, n):
    sd = x[:n].std(0, ddof=1)
    sd = np.where(sd > 1e-10, sd, 1.0)
    z = (x - x[:n].mean(0)) / sd
    cov = np.atleast_2d(np.cov(z[:n], rowvar=False))
    if np.linalg.eigvalsh(cov).min() < 1e-8:
        cov += np.eye(len(cov)) * 1e-8
    return np.linalg.inv(np.linalg.cholesky(cov)).T / sd[:, None]


def cis(old, n, proxy, before, reject):
    keys = ACTIONS["CISFraud"]
    x = encode(old[keys], n)
    trans = metric(x, n)
    new = old.copy()
    best = np.full(len(old), np.inf)
    columns = encode(old[keys].iloc[:n], n, names=True)
    for block in (CORE, keys):
        ref = old.copy()
        for k in block:
            ref[k] = old[k].iloc[0]

        ref["transaction_amt"] = (old.transaction_amt + ref.transaction_amt) / 2
        static = proxy.scores(ref)
        effect = before - static

        active = [k in block or any(k.startswith(col + "_") for col in block) for k in columns]
        weight = np.asarray(active, dtype=float)
        weight[columns.get_loc("transaction_amt")] = 0.5
        coords = (x * weight) @ trans
        amount = old.transaction_amt.to_numpy()
        device = old.device_type.to_numpy()
        known = np.isin(device, ["mobile", "desktop"])
        for start in range(0, len(reject), 128):
            ix = reject[start : start + 128]
            ok = static[ix, None] + effect[None, :n] >= 1e-9
            ok &= (amount[None, :n] >= 0) & (amount[None, :n] <= 2 * amount[ix, None])
            ok &= (device[ix, None] == device[None, :n]) | (known[ix, None] & known[None, :n])
            if block == keys:
                for k in ["has_identity"] + MAIL:
                    v = old[k].to_numpy()
                    if k in MAIL:
                        v = v == "__MISSING__"
                    ok &= v[ix, None] == v[None, :n]
            d = cdist(coords[ix], coords[:n])
            d[~ok] = np.inf
            pick = d.argmin(1)
            dist = d[np.arange(len(ix)), pick]
            good = dist < best[ix]
            chosen = ix[good]
            best[chosen] = dist[good]
            for k in block:
                value = old[k].to_numpy()[pick[good]]
                if k == "transaction_amt":
                    value = (value + amount[chosen]) / 2
                new.loc[chosen, k] = value
    return new, best


def allowed(ds, old, a):
    n = len(old)
    if ds == "Credit":
        current = old["LIMIT_BAL"].to_numpy()[:, None]
        valid = (a["LIMIT_BAL"].to_numpy()[None, :] <= 1.5 * current) & (
            a["LIMIT_BAL"].to_numpy()[None, :] >= 0.5 * current
        )
        for k, b in enumerate(CYCLES, 1):
            valid &= np.maximum(a[b].to_numpy(), 0) <= np.maximum(old[b].to_numpy()[:, None], 0)
            valid &= a[f"BILL_AMT{k}"].to_numpy() <= current * 1.1
            valid &= a[f"PAY_AMT{k}"].to_numpy() <= current
        return valid
    return np.ones((n, len(a)), dtype=bool)


def _joint(ds, train, y, test, *, C, target=0.8):
    proxy = Proxy(ds, train, y, C=C)
    old = pd.concat([train, test], ignore_index=True)
    before = proxy.scores(old)
    n = len(train)
    keys = ACTIONS[ds]

    ref = old.copy()
    for col in keys:
        ref[col] = train[col].iloc[0]
    static = proxy.scores(ref)
    effect = before - static
    x = encode(old[keys], n)
    if not np.isfinite(x).all():
        raise ValueError(f"{ds}: invalid action values")
    trans = metric(x, n)
    coords = (x - x[:n].mean(0)) @ trans
    pick = np.arange(len(old))
    dist = np.zeros(len(old))
    reject = np.flatnonzero(before < 0)
    for start in range(0, len(reject), 128):
        ix = reject[start : start + 128]
        ok = static[ix, None] + effect[None, :n] >= 1e-9
        ok &= allowed(ds, old.iloc[ix], train)
        D = cdist(coords[ix], coords[:n])
        D[~ok] = np.inf
        idx = D.argmin(1)
        good = ok.any(1)
        pick[ix[good]] = idx[good]
        dist[ix[good]] = D[good, idx[good]]
    feasible = dist > 0
    lam = _price(before[:n], dist[:n], target)
    moved = feasible & (lam * dist < 1)
    new = old.copy()
    chosen = np.flatnonzero(moved)
    for key in keys:
        new.loc[chosen, key] = old[key].to_numpy()[pick[chosen]]
    after = proxy.scores(new)
    np.testing.assert_allclose(after, np.where(moved, static + effect[pick], before), atol=1e-7)
    if (after[moved] < 0).any() or (before[moved] >= 0).any():
        raise ArithmeticError("Response violates threshold")
    return dict(
        new=new,
        before=before,
        after=after,
        move=moved,
        feasible=feasible,
        distance=dist,
        lam=lam,
        price=lam * dist,
    )


def respond(ds, train, y, test, *, C, target=0.8):
    if ds != "CISFraud":
        return _joint(ds, train, y, test, C=C, target=target)
    proxy = Proxy(ds, train, y, C=C)
    old = pd.concat([train, test], ignore_index=True)
    before = proxy.scores(old)
    reject = np.flatnonzero(before < 0)
    n = len(train)
    new, d = cis(old, n, proxy, before, reject)
    feasible = np.isfinite(d)
    d = np.where(feasible, d, 0.0)
    lam = _price(before[:n], d[:n], target)
    moved = feasible & (lam * d < 1)
    for k in ACTIONS[ds]:
        new.loc[~moved, k] = old.loc[~moved, k]
    after = proxy.scores(new)
    if (after[moved] < 0).any() or (before[moved] >= 0).any():
        raise ArithmeticError("Response violates threshold")

    both = encode(pd.concat([old, new])[ACTIONS[ds]], n)
    dcheck = np.linalg.norm(
        (both[len(old) :] - both[: len(old)]) @ metric(both[: len(old)], n), axis=1
    )
    np.testing.assert_allclose(dcheck, np.where(moved, d, 0.0), rtol=1e-6, atol=1e-7)
    return dict(
        new=new,
        before=before,
        after=after,
        move=moved,
        feasible=feasible,
        distance=d,
        lam=lam,
        price=lam * d,
    )
