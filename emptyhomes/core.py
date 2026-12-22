"""Country-independent scoring and evaluation.

An adapter returns one row per home using these column names. Any column it cannot
fill is left as NaN; the rules and the model both cope with missing values.

    id, year_built, area_m2, stories, area_vacancy_rate, condition_bad (0..1),
    permits_recent, violations_recent, years_since_sale, label (optional, 0/1)
"""
import numpy as np
import pandas as pd

# Hand-set weights for places with no labelled examples (Spain today).
# Fixed before any evaluation was run. Do not tune them on the test data.
RULES = {
    "condition_bad": 3.0,      # visible neglect / failed building inspection
    "area_vacancy_rate": 2.0,  # homes around it are often empty
    "old_building": 1.0,
    "small_home": 0.5,
    "no_recent_permit": 0.5,   # nobody has invested in it lately
}


def _rank01(s: pd.Series) -> pd.Series:
    """Percentile rank in 0..1; missing values count as average."""
    return s.rank(pct=True).fillna(0.5)


def rule_score(df: pd.DataFrame) -> np.ndarray:
    empty = pd.Series(np.nan, index=df.index)
    col = lambda name: df[name] if name in df else empty
    parts = {
        "condition_bad": col("condition_bad").fillna(0),
        "area_vacancy_rate": _rank01(col("area_vacancy_rate")),
        "old_building": _rank01(-col("year_built")),
        "small_home": _rank01(-col("area_m2")),
        "no_recent_permit": (col("permits_recent").fillna(0) == 0).astype(float),
    }
    return sum(RULES[k] * v for k, v in parts.items()).to_numpy()


def top_k(score, k, seed=0):
    """Indices of the k best scores, ties broken at random."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -np.asarray(score)))
    return order[:k]


def evaluate(label, score, ks=(100, 500, 1000)) -> dict:
    """Precision and lift of the top of the list, plus average precision."""
    from sklearn.metrics import average_precision_score
    label = np.asarray(label)
    base = label.mean()
    out = {"homes": len(label), "base_rate": base,
           "avg_precision": average_precision_score(label, score)}
    for k in ks:
        if k <= len(label):
            p = label[top_k(score, k)].mean()
            out[f"precision@{k}"] = p
            out[f"lift@{k}"] = p / base if base else np.nan
    return out


def cross_val_scores(df, features, groups, seed=0):
    """Out-of-fold model scores. Whole groups (areas) are held out together."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    pred = np.zeros(len(df))
    y = df["label"].to_numpy()
    for train, test in GroupKFold(5).split(df, y, groups):
        model = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=300,
            min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=False, random_state=seed)
        model.fit(df.iloc[train][features], y[train])
        pred[test] = model.predict_proba(df.iloc[test][features])[:, 1]
    return pred


def total_from_two_lists(a, b, rounds=2000, seed=0):
    """Estimate how many cases exist, given two independent partial lists of them.

    The method biologists use to count fish (Chapman's version): the more the two lists
    overlap, the fewer cases both of them missed. If one list feeds the other, the overlap is
    too big and the estimate too low. Returns the estimate and a rough 95% range.
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)

    def estimate(a, b):
        return (a.sum() + 1) * (b.sum() + 1) / ((a & b).sum() + 1) - 1

    seen = np.flatnonzero(a | b)
    if not len(seen):
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    picks = [rng.choice(seen, len(seen)) for _ in range(rounds)]
    low, high = np.percentile([estimate(a[i], b[i]) for i in picks], [2.5, 97.5])
    return estimate(a, b), low, high
