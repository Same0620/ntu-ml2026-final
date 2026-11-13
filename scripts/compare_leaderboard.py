"""Compare our replayed Phase 2 scores with every team on the site's daily leaderboards.

Input:
  data/leaderboard/state_<date>.json   the site's daily Phase 2 scores, copied from the logged-in page
                                       (dates, team names, rows [date idx, team idx, score, submitted UTC, auto])
  outputs/phase2_replay/scores.csv     our replay (scripts/replay_phase2.py), incl. all_1 = the day's market move m
Output (outputs/leaderboard/):
  daily.csv   per session: teams, where our method would rank, median / best team, all 1s
  teams.csv   per team: days, average, total, our average on the same days, days we beat them,
              market exposure (slope of their daily score on m) and share of all-1s / all-0s days

Usage:  python scripts/compare_leaderboard.py [--method lgbm_res_bag] [--state data/leaderboard/state_2026-11-11.json]
"""
import _setup  # noqa: F401

import argparse
import json

import numpy as np
import pandas as pd

from src.core import paths

OUT = paths.OUTPUTS / "leaderboard"
BIG = 0.015    # "big market day": |average return of the 50 stocks| >= 1.5%
K_BAND = (16, 37)   # counts of 1s our own market-neutral rule uses (1st-99th percentile, 2022-2026)
TOP = 10            # "top teams": best averages among teams with 5+ scored days


def score_range_by_k(r):
    """For k = 0..n ones: the lowest and highest score any file with exactly k ones could get that day.
    score = (2 * sum of r over the 1s - sum of all r) / n."""
    r = np.sort(np.asarray(r, dtype=float))[::-1]
    n, tot = len(r), r.sum()
    cs = np.concatenate([[0.0], np.cumsum(r)])
    k = np.arange(n + 1)
    return (2 * (tot - cs[n - k]) - tot) / n, (2 * cs[k] - tot) / n    # 1s on the worst / best k stocks


def classify(score, m, r, tol=1e-6):
    """'all_in' (all 1s or all 0s), 'tilted' (no file with K_BAND ones can reach this score, so the team
    must have leaned on the market) or 'neutral_ok'. Also the range of possible counts of 1s."""
    lo, hi = score_range_by_k(r)
    ks = np.flatnonzero((lo - tol <= score) & (score <= hi + tol))
    kmin, kmax = (int(ks.min()), int(ks.max())) if len(ks) else (-1, -1)
    if abs(abs(score) - abs(m)) < 2e-6:
        cat = "all_in"
    elif not ((ks >= K_BAND[0]) & (ks <= K_BAND[1])).any():
        cat = "tilted"
    else:
        cat = "neutral_ok"
    return cat, kmin, kmax


def top_teams_clean(lb, teams, us, m, rets):
    """Top teams vs us only on their days without a provable market bet."""
    top = teams[teams["days"] >= 5].head(TOP).index
    rows = []
    for _, x in lb[lb["team"].isin(top)].iterrows():
        cat, kmin, kmax = classify(x["score"], m[x["date"]], rets[x["date"]])
        rows.append(dict(team=x["team"], date=x["date"], score=x["score"], ours=us[x["date"]], m=m[x["date"]],
                         category=cat, k_min=kmin, k_max=kmax))
    td = pd.DataFrame(rows)
    clean = td[td["category"] == "neutral_ok"]
    per = td.groupby("team").agg(days=("date", "size"),
                                 all_in=("category", lambda c: (c == "all_in").sum()),
                                 tilted=("category", lambda c: (c == "tilted").sum()))
    per = per.join(clean.groupby("team").agg(clean_days=("date", "size"), their_avg=("score", "mean"),
                                             our_avg=("ours", "mean"),
                                             we_beat=("score", lambda s: int((us[clean.loc[s.index, "date"]].to_numpy() > s.to_numpy()).sum()))))
    per["gap"] = per["our_avg"] - per["their_avg"]
    calm = clean[clean["m"].abs() < BIG]     # stricter: also drop big market days, where a partial lean hides
    per = per.join(calm.groupby("team").agg(calm_days=("date", "size"), their_calm=("score", "mean"),
                                            our_calm=("ours", "mean")))
    per = per.reindex(top)

    def pool(x):
        d = x["ours"] - x["score"]
        return dict(team_days=len(d), their_avg=x["score"].mean(), our_avg=x["ours"].mean(),
                    gap=d.mean(), t=d.mean() / d.std() * np.sqrt(len(d)), we_beat_share=(d > 0).mean())
    return td, per, {"no provable market bet": pool(clean), "same, big market days dropped": pool(calm)}


def load_state(path):
    s = json.loads(open(path, encoding="utf-8").read())
    lb = pd.DataFrame(s["rows"], columns=["d", "t", "score", "submitted_utc", "auto"])
    lb["date"] = [s["dates"][i] for i in lb["d"]]
    lb["team"] = [s["teams"][i] for i in lb["t"]]
    return s, lb[["date", "team", "score", "submitted_utc", "auto"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="lgbm_res_bag")
    ap.add_argument("--state", default=None, help="default: the newest data/leaderboard/state_*.json")
    args = ap.parse_args()
    path = args.state or sorted((paths.DATA / "leaderboard").glob("state_*.json"))[-1]
    s, lb = load_state(path)
    ours = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "scores.csv", dtype={"date": str}).set_index("date")
    me = s.get("myTeam")
    lb = lb[lb["date"].isin(ours.index)]
    m = ours["all_1"]                                   # the day's average return = score of all 1s
    us = ours[args.method]

    # ---- per session
    rows = []
    for d, g in lb.groupby("date"):
        o = us[d]
        rows.append(dict(date=d, teams=len(g), ours=o, our_rank=1 + int((g["score"] > o).sum()),
                         beat_share=(g["score"] < o).mean(), median_team=g["score"].median(),
                         best_team=g["score"].max(), all_1=m[d], best_possible=ours.loc[d, "best"],
                         all_in_teams=int((np.abs(np.abs(g["score"]) - abs(m[d])) < 2e-6).sum()),
                         my_team=g.loc[g["team"] == me, "score"].sum() if (g["team"] == me).any() else np.nan))
    daily = pd.DataFrame(rows).set_index("date")

    # ---- per team
    trows = []
    for team, g in lb.groupby("team"):
        g = g.set_index("date")
        x, mm, o = g["score"], m[g.index], us[g.index]
        beta = np.polyfit(mm, x, 1)[0] if len(g) >= 5 else np.nan
        allin = (np.abs(np.abs(x) - np.abs(mm)) < 2e-6).mean()
        big = mm.abs() >= BIG
        trows.append(dict(team=team, days=len(g), avg=x.mean(), total=x.sum(), ours_same_days=o.mean(),
                          we_beat_days=int((o > x).sum()), market_beta=beta, all_in_share=allin,
                          big_days=int(big.sum()), avg_big=x[big].mean(), ours_big=o[big].mean(),
                          avg_normal=x[~big].mean(), ours_normal=o[~big].mean()))
    teams = pd.DataFrame(trows).set_index("team").sort_values("avg", ascending=False)

    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "daily.csv", encoding="utf-8-sig")
    teams.to_csv(OUT / "teams.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.unicode.east_asian_width", True)
    print(f"{path.name}: {lb['date'].nunique()} scored sessions, {lb['team'].nunique()} teams; ours = {args.method}\n")
    print(daily.round(6).to_string())
    print(f"\nOur rank: median {daily['our_rank'].median():.0f}; we beat {daily['beat_share'].mean():.0%} of "
          f"the teams on an average day; top half on {(daily['beat_share'] >= 0.5).sum()} of {len(daily)} days")
    print("\nTeams with 5+ scored days (market_beta: 1 = all-1s every day, -1 = all-0s, 0 = no market bet):")
    print(teams[teams["days"] >= 5].round(4).to_string())
    big = teams[teams["days"] >= 5]
    print(f"\nWe beat {(big['ours_same_days'] > big['avg']).sum()} of {len(big)} such teams on their own days. "
          f"Median |market_beta| of the top 5 by average: {big.head(5)['market_beta'].abs().median():.2f}, "
          f"of the rest: {big.iloc[5:]['market_beta'].abs().median():.2f}.")
    nb = daily["all_1"].abs() >= BIG
    print(f"Big market days (|m| >= {BIG:.1%}): {', '.join(daily.index[nb])}. On those days we averaged "
          f"{daily.loc[nb, 'ours'].mean():+.4f} vs median team {daily.loc[nb, 'median_team'].mean():+.4f}; "
          f"on the other days {daily.loc[~nb, 'ours'].mean():+.4f} vs {daily.loc[~nb, 'median_team'].mean():+.4f}.")
    w = big[big["days"] >= 8]
    print(f"Teams with 8+ days: big days avg {w['avg_big'].mean():+.4f} (ours {w['ours_big'].mean():+.4f}), "
          f"normal days avg {w['avg_normal'].mean():+.4f} (ours {w['ours_normal'].mean():+.4f})")

    # ---- top teams, only on days without a provable market bet
    pr = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "predictions.csv", dtype={"date": str, "sid": str})
    pr = pr[pr["method"] == pr["method"].iloc[0]]
    rets = {d: g["r"].to_numpy() for d, g in pr.groupby("date")}
    td, per, pooled = top_teams_clean(lb, teams, us, m, rets)
    td.to_csv(OUT / "top_team_days.csv", index=False, encoding="utf-8-sig")
    per.to_csv(OUT / "top_teams_clean.csv", encoding="utf-8-sig")
    print(f"\nTop {TOP} teams (5+ days), each day classified from its score: all_in = exactly all 1s / all 0s; "
          f"tilted = no file with {K_BAND[0]}-{K_BAND[1]} ones reaches that score (a market bet); "
          f"the rest are compared with us:")
    print(per.round(4).to_string())
    for name, p in pooled.items():
        print(f"Pooled, {name}: {p['team_days']} team-days, theirs {p['their_avg']:+.4f}, ours {p['our_avg']:+.4f}, "
              f"gap {p['gap']:+.4f} (t {p['t']:+.2f}), we beat them on {p['we_beat_share']:.0%}")
    flagged = td[td["category"] != "neutral_ok"].sort_values(["date", "team"])
    print("\nTheir market-bet days (k_min-k_max = the counts of 1s that could produce the score):")
    print(flagged[["date", "team", "score", "m", "category", "k_min", "k_max", "ours"]].round(4).to_string(index=False))
    print(f"\nsaved {OUT.relative_to(paths.ROOT)}/daily.csv, teams.csv")


if __name__ == "__main__":
    main()
