import numpy as np
import pandas as pd
import pytest

from emptyhomes import core
from score_field_check import summarise


def test_rules_rank_neglected_old_home_above_new_one():
    df = pd.DataFrame({"year_built": [1920, 2015], "area_m2": [50, 120],
                       "condition_bad": [1.0, 0.0]})
    s = core.rule_score(df)
    assert s[0] > s[1]


def test_rules_work_with_missing_columns():
    s = core.rule_score(pd.DataFrame({"year_built": [1980, np.nan]}))
    assert np.isfinite(s).all()


def test_perfect_score_has_full_precision_and_lift():
    label = np.array([1, 0, 0, 0] * 5)
    r = core.evaluate(label, label.astype(float), ks=(5,))
    assert r["precision@5"] == 1.0 and r["lift@5"] == 4.0


def test_field_check_shares_and_gap():
    sheet = pd.DataFrame({"check_id": [1, 2, 3, 4], "homes_checked": [10, 10, 10, 10],
                          "homes_empty": [3, 1, 0, ""]})
    key = pd.DataFrame({"check_id": [1, 2, 3, 4], "arm": ["top", "top", "random", "random"]})
    r = summarise(sheet, key, draws=200)
    assert r["top_share_empty"] == 0.2 and r["random_share_empty"] == 0.0


def test_field_check_rejects_impossible_counts():
    sheet = pd.DataFrame({"check_id": [1], "homes_checked": [1], "homes_empty": [2]})
    with pytest.raises(ValueError):
        summarise(sheet, pd.DataFrame({"check_id": [1], "arm": ["top"]}), draws=10)
