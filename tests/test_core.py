import numpy as np
import pandas as pd
import pytest

from emptyhomes import core, exact, market, signals
from emptyhomes.adapters import ine2011, ine2021
from emptyhomes.adapters import spain_ownerless as ownerless
from emptyhomes.adapters import zaragoza_complaints as complaints
from emptyhomes.adapters.zaragoza import address_key
from emptyhomes.adapters.zaragoza_planning import classify, clue
from emptyhomes.core import total_from_two_lists
from run_family import is_family, walking_order, walks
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


def test_two_lists():
    a, b = np.zeros(1000, bool), np.zeros(1000, bool)
    a[:50], b[25:75] = True, True  # half of each list is on the other: about 100 in total
    total, low, high = total_from_two_lists(a, b)
    assert 95 < total < 105 and low < total < high
    assert total_from_two_lists(np.zeros(5), np.zeros(5)) == (0, 0, 0)


@pytest.mark.parametrize("text, expected", [
    ("El edificio de al lado está abandonado desde hace años", True),
    ("En el tercero no vive nadie", True),
    ("Hay una moto abandonada en la acera", False),
])
def test_complaint_says_empty(text, expected):
    assert bool(complaints.SAYS_EMPTY.search(text)) == expected


def test_complaints_drop_contact_details():
    text = complaints.clean("Llamen al 612 345 678 o a ana@example.com, DNI 12345678Z, calle Mayor 12")
    assert "612" not in text and "@" not in text and "12345678" not in text and "Mayor 12" in text


def test_ownerless_facts_and_robots():
    f = ownerless.facts("Anuncio de investigación de un inmueble en el término municipal de Cádiz.",
                        "Finca urbana sita en la calle Falsa, 15 Es:1 Pl:00 Pt:03, superficie construida de 44 m² "
                        "y con referencia catastral 1234567AB1234C0001DE.")
    assert (f["municipality"], f["kind"], f["m2"], f["reference"]) == ("Cádiz", "flat", "44", "1234567AB1234C0001DE")
    assert f["street"] == "calle Falsa, 15"
    robots = "User-agent: *\nDisallow: /diario_boe/xml.php?\nDisallow: /diario_boe/txt.php?id=BOE-B-1\n"
    assert not ownerless.allowed("/diario_boe/xml.php?id=BOE-B-2", robots)
    assert not ownerless.allowed("/diario_boe/txt.php?id=BOE-B-1", robots)
    assert ownerless.allowed("/diario_boe/txt.php?id=BOE-B-2", robots)
    page = '<div id="textoxslt"><p>Finca en calle Falsa 1.</p></div><p class="linkSubir">Subir</p>Avda. Oficina 54'
    assert ownerless.notice_text(page) == "Finca en calle Falsa 1."


def _town(n=40):
    return pd.DataFrame({"id": [f"{i:014d}" for i in range(n)], "homes": 10, "year_built": 1970, "area_m2": 80.0,
                         "floors": 5, "lon": -0.88 + np.arange(n) * 0.001, "lat": 41.65, "score": 1.0,
                         "share_unregistered": 0.3})


def test_market_features_never_see_the_future():
    town, day = _town(), pd.Timestamp("2024-01-01")
    past = pd.DataFrame({"flat": ["a", "b"], "id": town.id[:2], "date": pd.to_datetime(["2023-06-01", "2022-03-01"])})
    future = pd.DataFrame({"flat": ["c"], "id": town.id[:1], "date": pd.to_datetime(["2024-06-01"])})
    both = pd.concat([past, future])
    pd.testing.assert_frame_equal(market.features(town, past, day), market.features(town, both, day))
    assert market.came_to_market(town, both, day, pd.Timestamp("2025-01-01")).tolist()[:2] == [1, 0]


def test_bulk_certificates_are_ignored(tmp_path):
    rows = [("12345678901234%04dAB/0" % i, "2024-01-01", "CL FALSA 1 Pl: 0%d Pt: A" % i) for i in range(5)]
    rows += [("99999999999999%04dAB/0" % 1, "2024-01-01", "CL FALSA 2 Pl: 03 Pt: B")]
    c = pd.DataFrame(rows, columns=["refcatastral", "fec_emision", "direccion"]).assign(tipoedi="Bloque: Vivienda individual")
    c.to_csv(tmp_path / "c.csv", index=False)
    kept = market.flat_certificates(tmp_path / "c.csv")
    assert kept.id.tolist() == ["99999999999999"] and kept.door.tolist() == ["Pl: 03 Pt: B"]


def test_family_blocks_and_walks():
    town = _town()
    town.loc[0, "share_unregistered"], town.loc[1, "area_m2"] = 0.9, 40  # mostly empty; tiny flats
    assert is_family(town).tolist() == [False, False] + [True] * 38
    town["walk"] = walks(town)
    assert town.walk.gt(0).all() and town.walk.value_counts().max() <= 10
    assert walking_order(town.sample(frac=1, random_state=0)).lon.is_monotonic_increasing


def test_exact_flats_are_above_the_top_resident_floor(tmp_path):
    a, b, c = "A" * 14, "B" * 14, "C" * 14
    rows = [(a, 1, "03", "B"), (a, 2, "05", "A"), (a, 3, "AT", "A"), (b, 1, "01", "A"), (c, 1, "04", "A"), (c, 2, "04", "B")]
    pd.DataFrame({"refcatastral": [f"{i}{n:04d}XX/0" for i, n, _, _ in rows], "fec_emision": "2020-01-01", "superficie": 80,
                  "direccion": [f"CL FALSA 1 Es: 2 Pl: {f} Pt: {d}" for _, _, f, d in rows],
                  "tipoedi": "Bloque: Vivienda individual"}).to_csv(tmp_path / "c.csv", index=False)
    buildings = pd.DataFrame({"id": [a, b, c], "share_unregistered": [0.3, 1.0, 0.1], "homes_unregistered": [3, 4, 1],
                              "top_floor_with_residents": [4, np.nan, 3]})
    found = exact.nobody_registered(exact.flats(tmp_path / "c.csv"), buildings)
    # Building c has two flats above the line but one unregistered home: its floor numbers cannot match.
    assert sorted(zip(found.id, found.floor_text, found.door, found.stair)) == [(a, "05", "A", "2"), (b, "01", "A", "2")]


def _streets():
    years = np.repeat([1930, 1965, 1985, 2010], 50)
    return pd.DataFrame({"year_built": years, "floors": 6, "homes": 12, "share_unregistered": 0.2, "homes_unregistered": 2.0})


def test_census_model_matches_the_raw_shares():
    t = pd.read_csv(ine2011.TABLE)
    uses = t[["lived_in", "second_home", "empty"]]
    for decade, year in ((0, 1930), (3, 1965), (5, 1985)):
        real = uses["empty"][t.decade == decade].sum() / uses[t.decade == decade].to_numpy().sum()
        like = t[(t.decade == decade)]
        homes = pd.DataFrame({"year_built": year, "floors": like.floors + 1, "homes": np.array([4, 5, 10, 20, 30, 40, 70])[like["size"].astype(int)]})
        weight = uses[t.decade == decade].sum(axis=1).to_numpy()
        assert abs(np.average(ine2011.empty_like_2011(homes), weights=weight) - real) < 0.04


def test_chance_empty_adds_up_to_the_known_total():
    d = _streets()
    chance = ine2011.chance_empty(d, level=100)
    assert (chance * d.homes_unregistered).sum() == pytest.approx(100, rel=0.02)
    assert chance[0] > chance[60] > chance[110]  # older homes are empty more often


def test_named_flats_go_stale():
    assert ine2011.chance_today(0.4, 0) == pytest.approx(0.4)
    assert 0.05 < ine2011.chance_today(0.4, 3) < ine2011.chance_today(0.4, 1) < 0.4
    assert ine2011.chance_today(0.4, 50) == pytest.approx(0.05, abs=0.001)


def test_door_checks_move_the_chances():
    chance = np.full(40, 0.25)  # ten empty homes expected
    assert ine2011.learn(chance, np.r_[np.ones(10), np.zeros(30)]) == 1
    assert ine2011.learn(chance, np.ones(40)) == 3
    assert ine2011.learn(np.array([]), np.array([])) == 1


def test_training_uses_only_periods_that_ended_before_today():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": [f"b{i}" for i in range(400)], "homes": 10, "year_built": 1970, "area_m2": rng.uniform(50, 100, 400),
                       "floors": 5, "lat": rng.uniform(41.6, 41.7, 400), "lon": rng.uniform(-0.95, -0.85, 400)})
    when = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 3600, 3000), unit="D")
    c = pd.DataFrame({"id": rng.choice(df.id, 3000), "flat": [f"f{i}" for i in range(3000)], "date": when})
    today = pd.Timestamp("2023-01-01")
    x = market.features(df, c, today)
    past_only = market.train(df, c[c.date <= today], today, windows=3).predict(x)
    assert np.allclose(market.train(df, c, today, windows=3).predict(x), past_only)


def test_2021_file_keeps_only_flats_of_the_town(tmp_path):
    raw = tmp_path / "homes.tab"
    raw.write_text("CPRO\tCMUN\tTIPO_VIV\tSUPERF\tPLANTAS_sr\tTIPO_EDIF\tANOCO\n"
                   "50\t297\t0\t38\t5\t3\t1985\n50\t297\t1\t90\t5\t3\t1985\n"
                   "50\t297\t1\t90\t2\t1\t1985\n28\t079\t0\t38\t5\t3\t1985\n")
    d = ine2021.flats(raw)
    assert d.m2.tolist() == [38, 90] and d.not_main.tolist() == [1, 0]
    t = ine2021.table(d).set_index("m2").not_main
    assert t["to 40"] == 1 and t["80-90"] == 0


def test_signal_strength_finds_a_real_effect_and_not_noise():
    rng = np.random.default_rng(0)
    real, noise, groups = rng.normal(size=6000), rng.normal(size=6000), np.arange(6000) // 10
    one = np.ones(6000)
    y = (rng.random(6000) < 1 / (1 + np.exp(2 - np.log(2) * real))) * 1.0
    times, z = signals.strength(real, one[:, None], y, one, 0 * one, groups, counts=False)
    assert 1.8 < times < 2.2 and z > 10
    assert abs(signals.strength(noise, one[:, None], y, one, 0 * one, groups, counts=False)[1]) < 3


def test_side_by_side_groups_only_close_buildings():
    from run_investor import side_by_side
    d = pd.DataFrame({"lon": [0, 20 / 83000, 40 / 83000, 500 / 83000], "lat": [0.0, 0, 0, 0]})
    a = side_by_side(d)
    assert a[0] == a[1] == a[2] != a[3]


def test_blind_test_pairs_same_kind_and_never_reuses_a_flat():
    from make_blind_test import similar
    ours = pd.DataFrame({"flat": ["a", "b", "c"], "flat_m2": [70, 70, 150], "year_built": [1965, 1965, 1965]})
    others = pd.DataFrame({"flat": ["x", "y", "z"], "flat_m2": [75, 72, 40], "year_built": [1968, 1961, 1965]})
    out = similar(ours, others)
    assert sorted(out.other) == ["x", "y"] and list(out.flat) == ["a", "b"]


def test_syracuse_reads_water_and_empty(tmp_path):
    from emptyhomes.adapters import syracuse
    pd.DataFrame({"id": [1, 2, 3], "kind": ["Single Family"] * 2 + ["Parking"], "empty": ["Y", "N", "Y"], "water": ["I", "A", "I"],
                  "year_built": ["1950", "0000", "0"], "value": ["1,000", "5", "5"], "area": ["n"] * 3}).to_csv(tmp_path / "2024.csv", index=False)
    d = syracuse.load(tmp_path, 2024)
    assert list(d["empty"]) == [1, 0] and list(d.water_off) == [1, 0] and d.value[0] == 1000 and np.isnan(d.year_built[1])


def test_syracuse_addresses_match_across_files():
    from emptyhomes.adapters.syracuse import same_address
    assert same_address("435 Ellis Street Syracuse, New York, 13210") == same_address("435 ELLIS ST")
    assert same_address("308 Kennedy St E") == same_address("308 E KENNEDY ST") != same_address("310 E KENNEDY ST")
