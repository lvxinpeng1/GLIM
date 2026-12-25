import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

MAX_BATCH_ROWS = 5000
FIXED_BATCHES = {"Student": 1, "German": 1, "Spam": 3, "Adult": 5, "Diabetes": 14}
SEEDS = (684, 685, 686, 687, 688)
FILES = {
    "CISFraud": ("fraud_features.parquet", "fraud_features.csv"),
    "PhiUSIIL": ("PhiUSIIL_Phishing_URL_Dataset.csv",),
    "Credit": (
        "default of credit card clients.xls",
        "default of credit card clients.xlsx",
        "credit.csv",
    ),
    "Student": ("student-por.csv",),
    "German": ("german.data", "german.csv"),
    "Spam": ("spambase.data", "spam.csv"),
    "Adult": ("adult.zip", "adult.csv", "adult.data"),
    "Diabetes": ("diabetes_binary_health_indicators_BRFSS2015.csv", "diabetes.csv"),
}
ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]


CIS_DROP = (
    "transaction_id transaction_dt transaction_ts log_amt card1_txn_count card1_avg_amt "
    "card1_historical_fraud_rate email_txn_count email_historical_fraud_rate "
    "amt_vs_card_avg_ratio is_high_risk_product"
).split()
CIS_CATS = "card1 card2 card3 card5 addr1 addr2 M4_enc".split()


def _target(frame, *names):
    found = [c for c in names if c in frame]
    if len(found) != 1:
        raise ValueError(f"Expected one target from {names}, got {found}")
    y = frame.pop(found[0])
    if y.isna().any():
        raise ValueError("Missing target")
    return y


def _binary(y):
    y = pd.to_numeric(y, errors="raise")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Expected both binary classes")
    return y.to_numpy(dtype=np.int8)


def _read_tabular(ds, path):
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in (".xls", ".xlsx"):
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path, low_memory=False, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    groups = None
    if ds == "Credit":
        y = 1 - _binary(
            _target(df, "default.payment.next.month", "default payment next month", "default", "Y")
        )
        df.drop(columns=["ID", "id"], errors="ignore", inplace=True)
    elif ds == "CISFraud":
        y = 1 - _binary(_target(df, "is_fraud", "isFraud"))
        df.drop(columns=CIS_DROP, errors="ignore", inplace=True)
        for col in df.columns.intersection(CIS_CATS):
            df[col] = df[col].astype("string")
    elif ds == "PhiUSIIL":
        y = _binary(_target(df, "label"))
        groups = df["Domain"].astype("string").str.strip().str.lower().str.rstrip(".")
        if groups.isna().any() or (groups == "").any():
            raise ValueError("Domain is required for grouped URL splits")
        groups = groups.to_numpy(dtype=str)

        df.drop(
            columns=[
                "FILENAME",
                "URL",
                "Domain",
                "Title",
                "TLDLegitimateProb",
                "URLSimilarityIndex",
                "CharContinuationRate",
                "URLCharProb",
                "ObfuscationRatio",
                "LetterRatioInURL",
                "DegitRatioInURL",
                "SpacialCharRatioInURL",
                "URLTitleMatchScore",
            ],
            errors="ignore",
            inplace=True,
        )
    if not df.columns.is_unique or len(df) != len(y):
        raise ValueError("Inconsistent source columns or length")
    for col in df:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .replace("?", pd.NA)
                .fillna("__MISSING__")
                .astype(str)
            )
        elif pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    return df.reset_index(drop=True), y, groups, sha256(path.read_bytes()).hexdigest()


def _adult_part(source):
    frame = pd.read_csv(
        source, header=None, names=ADULT_COLUMNS, skipinitialspace=True, comment="|"
    )
    if frame.empty:
        raise ValueError("Empty Adult input file")
    return frame


def load(ds, data_dir):
    if ds not in FILES:
        raise ValueError(f"Unknown dataset: {ds}")
    root = Path(data_dir)
    candidates = (
        folder / name for name in FILES[ds] for folder in (root, root / ds, root / ds.lower())
    )
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"{ds}: expected {FILES[ds]} under {root}")
    if ds in {"CISFraud", "Credit", "PhiUSIIL"}:
        return _read_tabular(ds, path)
    if ds == "Adult" and path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            frames = []
            for member in ("adult.data", "adult.test"):
                name = next((n for n in z.namelist() if Path(n).name == member), None)
                if name is None:
                    raise ValueError(f"Missing {member} in adult.zip")
                with z.open(name) as part:
                    frames.append(_adult_part(part))
        d = pd.concat(frames, ignore_index=True)
    elif ds == "Adult" and path.suffix == ".data":
        test = path.with_name("adult.test")
        d = pd.concat([_adult_part(path), _adult_part(test)], ignore_index=True)
    elif ds == "German" and path.suffix == ".data":
        d = pd.read_csv(path, sep=r"\s+", header=None, names=[f"attr_{i}" for i in range(1, 22)])
    elif ds == "Spam" and path.suffix == ".data":
        d = pd.read_csv(path, header=None, names=[f"f_{i}" for i in range(57)] + ["label"])
    else:
        d = pd.read_csv(
            path, sep=";" if ds == "Student" else ",", low_memory=False, skipinitialspace=True
        )
    d.columns = d.columns.astype(str).str.strip()
    if ds == "Adult":
        d = d.rename(columns={"education-num": "education_num", "hours-per-week": "hours_per_week"})
        values = (
            _target(d, "income", "class", "label", "target").astype(str).str.strip().str.rstrip(".")
        )
        if set(values.unique()) <= {"0", "1"}:
            y = values.astype(int).to_numpy()
        else:
            if set(values.unique()) != {"<=50K", ">50K"}:
                raise ValueError("Unexpected Adult labels")
            y = (values == ">50K").astype(int).to_numpy()
    elif ds == "Diabetes":
        y = (
            (_target(d, "Diabetes_binary", "Diabetes_012").astype(float) == 0)
            .astype(int)
            .to_numpy()
        )
    elif ds == "German":
        values = (
            _target(d, "attr_21", "class", "Class", "target", "label")
            .astype(str)
            .str.strip()
            .str.lower()
        )
        if not set(values.unique()) <= {"0", "1", "2", "good", "bad", "positive", "negative"}:
            raise ValueError("Unexpected German labels")
        y = values.isin(["1", "good", "positive"]).astype(int).to_numpy()
    elif ds == "Spam":
        y = 1 - _target(d, "label", "class", "spam", "target").astype(int).to_numpy()
    elif ds == "Student":
        y = (_target(d, "G3").astype(float) >= 10).astype(int).to_numpy()

        d = d.drop(columns=["G1", "G2"], errors="ignore")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{ds}: expected both binary classes")
    d = d.reset_index(drop=True).replace([np.inf, -np.inf, "?"], np.nan)
    y = y.astype(np.int8)
    for c in d.columns:
        if not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].astype("string").fillna("__MISSING__").astype(str)
    digest = sha256(path.read_bytes())

    if ds == "Adult" and path.suffix == ".data":
        digest.update(test.read_bytes())
    return d, y, None, digest.hexdigest()


def _partition(a, b, rng):
    n = round(0.8 * len(a))
    if len(a) != len(b) or not 0 < n < len(a):
        raise ValueError("Insufficient rows for a balanced 80/20 split")
    a, b = rng.permutation(a), rng.permutation(b)
    return rng.permutation(np.r_[a[:n], b[:n]]), rng.permutation(np.r_[a[n:], b[n:]])


def splits(ds, y, seed, groups=None):
    if ds not in FILES or seed not in SEEDS:
        raise ValueError(f"Unknown dataset or seed: {ds}, {seed}")
    y = np.asarray(y)
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected both binary classes")
    rng = np.random.default_rng(seed)
    ids = np.arange(len(y))
    if groups is not None:
        ids = rng.permutation(ids)
        ids = ids[~pd.Index(groups[ids]).duplicated()]
    classes = [ids[y[ids] == label] for label in (0, 1)]
    per_class = min(map(len, classes))
    batches = FIXED_BATCHES.get(ds, (2 * per_class + MAX_BATCH_ROWS - 1) // MAX_BATCH_ROWS)
    if per_class == 0:
        raise ValueError(f"{ds} lacks a class after grouping")
    blocks_of_five, remainder = divmod(per_class, 5)
    blocks_per_batch, extra = divmod(blocks_of_five, batches)
    sizes = np.full(batches, 5 * blocks_per_batch, dtype=int)
    sizes[:extra] += 5
    sizes[extra] += remainder
    cuts = np.cumsum(sizes)[:-1]
    by_class = [np.split(rng.permutation(idx)[:per_class], cuts) for idx in classes]
    seen = np.zeros(len(y), dtype=bool)
    train_count = 0
    for batch, (a, b) in enumerate(zip(*by_class, strict=True), 1):
        tr, te = _partition(a, b, rng)
        fit, val = _partition(tr[y[tr] == 0], tr[y[tr] == 1], rng)
        rows = np.r_[tr, te]
        if seen[rows].any() or len(np.unique(rows)) != len(rows):
            raise ValueError(f"{ds} batch {batch}: duplicate source row")
        if not np.array_equal(np.sort(np.r_[fit, val]), np.sort(tr)):
            raise ValueError(f"{ds} batch {batch}: invalid inner partition")
        if groups is not None and np.intersect1d(groups[tr], groups[te]).size:
            raise ValueError("Domain overlap")
        seen[rows] = True
        train_count += len(tr)
        yield batch, batches, tr, te, fit, val
    if train_count != 2 * round(0.8 * per_class):
        raise ValueError(f"{ds}: incorrect overall train/test split")
    if any(seen[idx].sum() != per_class for idx in classes):
        raise ValueError(f"{ds}: incomplete balanced coverage")
