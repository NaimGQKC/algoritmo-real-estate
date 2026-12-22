"""Throw every signal at the problem, then keep only what improves the leads. Result: none of these do."""
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from emptyhomes import market, signals
from emptyhomes.adapters import ine2011, zaragoza_complaints as complaints
from run_family import is_family
from run_market import DATA, MONTHS, OUT, blocks

LUCK = 3.5  # with this many signals tried, a z score under 3.5 can be plain luck


def screen(x, section, targets) -> pd.DataFrame:
    rows, z = [], signals.standard(x)
    for i, name in enumerate(x):
        row = {"signal": name}
        for target, (use, base, y, weight, offset, counts) in targets.items():
            groups = pd.factorize(section[use])[0]
            row[target], row[target + "_z"] = signals.strength(z[use, i], base[use], y[use], weight[use], offset[use], groups, counts)
        rows.append(row)
    return pd.DataFrame(rows)


def lift(score, came, homes, i, top=0.1) -> float:
    order = i[np.argsort(-score[i], kind="stable")]
    best = order[np.cumsum(homes[order]) <= top * homes[order].sum()]
    return (came[best].sum() / homes[best].sum()) / (came[i].sum() / homes[i].sum())


def pile_on(df, certificates, x, section, past, today) -> list[dict]:
    """Does the market model get better with all the signals, or with more history?"""
    homes, came = df.homes.to_numpy(), market.came_to_market(df, certificates, past, today)
    now = market.features(df, certificates, past)
    guess = lambda windows: market.train(df, certificates, past, windows=windows).predict(now)
    guess_all = lambda windows: market.train(df, certificates, past, windows=windows, extra=x).predict(now.join(x))
    one = guess(1)
    scores = {"one period of history": one, "one period and all signals": guess_all(1),
              "three periods of history": guess(3), "three periods and all signals": guess_all(3)}
    rng, code = np.random.default_rng(0), pd.factorize(section)[0]
    members = [np.flatnonzero(code == k) for k in range(code.max() + 1)]
    picks = [np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]) for _ in range(200)]
    rows = []
    for name, s in scores.items():
        gain = np.percentile([lift(s, came, homes, i) - lift(one, came, homes, i) for i in picks], [2.5, 97.5])
        rows.append({"test": f"market, best 10% of flats, from {past:%Y-%m}", "model": name, "score": lift(s, came, homes, np.arange(len(df))),
                     "gain_low": gain[0], "gain_high": gain[1]})
    return rows


def neglect(df, x, base, reported, picks=4, repeats=6) -> list[dict]:
    """Do signals help to find buildings with reports of neglect, in parts of the city not learned from?"""
    base, z = signals.standard(pd.DataFrame(base[:, 1:])), signals.standard(x)
    cell = pd.factorize(pd.cut(df.lon, 12, labels=False) * 100 + pd.cut(df.lat, 12, labels=False))[0]
    model = lambda: LogisticRegression(max_iter=300)
    rows = []
    for name, columns in {"what we already use": [], "4 best signals, reports nearby left out": [i for i, c in enumerate(x) if c != "neglect_reports_30_150m"],
                          "4 best signals": list(range(x.shape[1]))}.items():
        scores = []
        for seed in range(repeats):
            fold = np.random.default_rng(seed).permutation(cell.max() + 1)[cell] % 5
            guess = np.zeros(len(df))
            for k in range(5):
                a, b, chosen = fold != k, fold == k, []
                if columns:  # choose signals without looking at the area being tested
                    left = reported[a] - model().fit(base[a], reported[a]).predict_proba(base[a])[:, 1]
                    size = np.abs(left @ z[a]) / np.sqrt((left ** 2) @ (z[a] ** 2) + 1e-9)
                    chosen = sorted(columns, key=lambda i: -size[i])[:picks]
                both = np.c_[base, z[:, chosen]]
                guess[b] = model().fit(both[a], reported[a]).predict_proba(both[b])[:, 1]
            scores.append(roc_auc_score(reported, guess))
        rows.append({"test": "finding neglected buildings (0.5 is guessing)", "model": name, "score": np.mean(scores)})
    return rows


def main():
    signals.download(DATA / "signals")
    df, certificates = blocks(), market.flat_certificates(DATA / "certificates.csv")
    evidence = pd.read_csv(DATA / "evidence.csv", index_col="id")
    df = df[df.share_unregistered.notna()].reset_index(drop=True)
    reported = (df.id.isin(evidence.index[evidence.clues.notna()]) | df.id.isin(complaints.reports(DATA).index)).to_numpy() * 1
    x, section = signals.build(df, DATA / "signals", DATA / "blocks.csv", reported)

    today = certificates.date.max()
    past, earlier = today - pd.DateOffset(months=MONTHS), today - pd.DateOffset(months=2 * MONTHS)
    homes, share = df.homes.to_numpy(float), df.share_unregistered.clip(0, 1).to_numpy()
    came = market.came_to_market(df, certificates, past, today)
    expected = market.train(df, certificates, past).predict(market.features(df, certificates, past)) * homes
    one, none, like_2011 = np.ones(len(df)), np.zeros(len(df)), np.log(ine2011.empty_like_2011(df))
    known = np.c_[one, like_2011, np.log(homes), share, np.sqrt(share), share > 0.999]
    everyone, ours = one > 0, is_family(df).to_numpy()
    table = screen(x, section, {
        "unregistered": (everyone, np.c_[one, like_2011, np.log(homes), np.log(homes) ** 2], share, homes, none, False),
        "neglect_reported": (everyone, known, reported, one, none, False),
        "came_to_market": (everyone, one[:, None], came, one, np.log(expected), True),
        "came_to_market_our_blocks": (ours, one[:, None], came, one, np.log(expected), True)})
    table = table.sort_values("came_to_market_our_blocks_z", key=abs, ascending=False)
    table.round(2).to_csv(OUT / "zaragoza_signals.csv", index=False)
    print(table.round(2).to_string(index=False))
    for target in ("unregistered", "neglect_reported", "came_to_market", "came_to_market_our_blocks"):
        print(f"{target}: {(table[target + '_z'].abs() > LUCK).sum()} of {len(table)} signals beat luck")

    tests = pd.DataFrame(pile_on(df, certificates, x, section, past, today) + pile_on(df, certificates, x, section, earlier, past)
                         + neglect(df, x, known, reported))
    tests.round(3).to_csv(OUT / "zaragoza_signal_models.csv", index=False)
    print(tests.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
