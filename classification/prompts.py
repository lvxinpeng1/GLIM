import numpy as np
import pandas as pd

from .response import ACTIONS

TASKS = {
    "Credit": "1 = no default next month, 0 = default next month.",
    "CISFraud": "1 = legitimate card transaction, 0 = fraudulent card transaction.",
    "PhiUSIIL": "1 = legitimate website, 0 = phishing website.",
    "Adult": "1 = annual income above $50K, 0 = at most $50K.",
    "Diabetes": "1 = no diabetes, 0 = diabetes. GenHlth ranges from 1 (excellent) to 5 (poor). Age is an ordered age group.",
    "German": "1 = good credit, 0 = bad credit. Codes beginning with A are categorical. Amount is in DM.",
    "Spam": "1 = legitimate email, 0 = spam. Word and character frequencies are percentages. Omitted frequencies are zero.",
    "Student": "1 = passing final Portuguese grade (at least 10/20), 0 = failing. Failures counts previous failures. No interim grades are available.",
}


SPAM = (
    "make address all 3d our over remove internet order mail receive will people report addresses "
    "free business email you credit your font 000 money hp hpl george 650 lab labs telnet 857 "
    "data 415 85 technology 1999 parts pm direct cs meeting original project re edu table conference "
    "char_; char_( char_[ char_! char_$ char_# capitals_avg capitals_longest capitals_total"
).split()
GERMAN = (
    "checking months history purpose amount savings employment installment_rate personal guarantor "
    "residence property age other_plans housing existing_credits job dependents phone foreign_worker"
).split()
NAMES = {
    "Spam": {f"f_{i}": name for i, name in enumerate(SPAM)},
    "German": {f"attr_{i}": name for i, name in enumerate(GERMAN, 1)},
    "Student": {
        "Medu": "mother_education",
        "Fedu": "father_education",
        "higher": "wants_higher_education",
        "Dalc": "weekday_alcohol",
        "Walc": "weekend_alcohol",
        "schoolsup": "school_support",
    },
}


_RULES = {
    "Credit": "In a three-month planning scenario, recent repayments, balances and delays may change together. Earlier history and credit limits stay fixed.",
    "CISFraud": "Timing, amount, device class, product category and both email domains can vary in this simulation. Card details, identity availability, missing contact fields and account history stay fixed.",
    "PhiUSIIL": "In this simulation aggregate page presentation statistics can change together. The URL and domain attributes stay fixed.",
    "Student": "Study time and health may rise. Plans for higher education may change to yes. "
    "Absences, going out, alcohol use and free time may fall.",
    "German": "Months, amount and installment rate may fall without increasing monthly "
    "principal. Savings may rise and a guarantor may be added.",
    "Adult": "Education level and weekly hours may rise. Education name follows its level. "
    "Workclass may switch between paid categories.",
    "Diabetes": "BMI, GenHlth score and heavy drinking may fall. Physical activity and fruit "
    "and vegetable consumption may rise.",
}


def action_rule(ds):
    if ds == "Spam":
        words = ", ".join(NAMES[ds][k] for k in ACTIONS[ds])
        return f"Word percentages for {words} may increase or decrease, including to or from zero."
    return _RULES[ds]


def render(ds, frame):
    names = [NAMES.get(ds, {}).get(k, k) for k in frame]

    def val(v):
        if ds not in ACTIONS and pd.isna(v):
            return "NA"
        return f"{v:.10g}" if isinstance(v, float | np.floating) else str(v)

    return [
        " ".join(f"{k}={val(v)}" for k, v in zip(names, row, strict=True) if ds != "Spam" or v != 0)
        for row in frame.itertuples(index=False, name=None)
    ]


def prefix(ds, train, scores, ids, y, arm):
    pre = f"Classify {ds}. {TASKS[ds]} Predict the original true outcome y. IDs are arbitrary.\n"
    pre += (
        "s is a reference linear classifier score on the displayed features. Positive favors 1. "
        "Its decision cutoff is zero. It is an imperfect signal, not the true label.\n"
    )
    if arm == "aware":
        response = (
            "people make low-cost changes just sufficient for approval. True labels stay fixed. "
            if ds in ACTIONS
            else "people choose a minimum-cost feasible adjustment for approval. True labels stay fixed. "
        )
        pre += (
            "Training and query features are observed after possible adjustments. Some rejected "
            + response
            + action_rule(ds)
            + " Learn from the observed examples. "
            "A borderline approval may be a changed negative. Do not penalize everyone.\n"
        )
    rows = render(ds, train.iloc[ids])
    return (
        pre
        + "Labeled examples:\n"
        + "\n".join(
            f"ID={j+1} s={scores[i]:+.7f} {row} y={int(y[i])}"
            for j, (i, row) in enumerate(zip(ids, rows, strict=True))
        )
    )


def queries(ds, frame, scores):
    return [
        f"\nQuery: s={s:+.7f} {row}\nPredict y for this query only. Respond with a single digit 0 or 1."
        for s, row in zip(scores, render(ds, frame), strict=True)
    ]
