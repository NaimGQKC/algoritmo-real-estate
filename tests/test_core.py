import numpy as np
import pandas as pd
import pytest

from emptyhomes import core
from emptyhomes.adapters.zaragoza import address_key
from emptyhomes.adapters.zaragoza_planning import classify, clue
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
    key = pd.DataFrame({"check_id": [1, 2, 3, 4], "arm": ["whole", "whole", "random", "random"]})
    r = summarise(sheet, key, draws=200)
    assert r["whole_share_empty"] == 0.2 and r["random_share_empty"] == 0.0


def test_field_check_rejects_impossible_counts():
    sheet = pd.DataFrame({"check_id": [1], "homes_checked": [1], "homes_empty": [2]})
    with pytest.raises(ValueError):
        summarise(sheet, pd.DataFrame({"check_id": [1], "arm": ["top"]}), draws=10)


def test_addresses_written_differently_match():
    assert address_key("C/ San Miguel, 5, 2º izda") == address_key("Calle de San Miguel nº 5") == ("san miguel", 5)
    assert address_key("Plaza sin número") is None


@pytest.mark.parametrize("text, kind", [
    ("conceder a x licencia de demolicion de edificio de viviendas sito en c mayor n 1", "demolition"),
    ("denegar a x licencia de demolicion de edificio de viviendas sito en c mayor n 1", ""),
    ("conceder a x licencia de demolicion de naves industriales sitas en c mayor n 1", ""),
    ("conceder a la comunidad de propietarios licencia de rehabilitacion integral de edificio", ""),
    ("conceder a x licencia urbanistica de rehabilitacion integral de edificio para 18 viviendas", "building rebuild"),
    ("declarar el estado de ruina economica del edificio sito en la calle mayor 1", "ruin"),
])
def test_planning_decisions_are_classified(text, kind):
    assert classify(text) == kind


@pytest.mark.parametrize("text, expected", [
    ("requerir a la propiedad para que proceda al cegado de todos los huecos del edificio", "ordered to seal or clear it"),
    ("declarar la caducidad de la licencia urbanistica para demolicion de edificio en c mayor n 1", "licence lapsed"),
    ("conceder licencia de demolicion de edificio sito en c mayor n 1", "developer project"),
    ("conceder a la comunidad de propietarios rehabilitacion integral de edificio", ""),
    ("requerir a la propiedad para que repare la fachada", ""),
])
def test_clues(text, expected):
    assert clue(text) == expected
