"""Us vs every team on the Phase 2 leaderboard, with market bets removed.

Each team-day is classified from its score alone (scripts/compare_leaderboard.classify):
  all_in   exactly all 1s or all 0s (score = +-the day's average return)
  tilted   no file with a market-neutral count of 1s (16-37 of 50) can reach that score
  clean    the rest: the score is reachable by stock picking
Compared on clean days only (and, stricter, also without tilted days): per day, where our
replayed score (outputs/phase2_replay/scores.csv, scripts/replay_phase2.py) ranks among the clean
submissions; per team, our average vs theirs on that team's clean days.
Our replay is what the method would have scored with today's code; it was not submitted.

    python scripts/leaderboard_clean.py [--method lgbm_res_bag]
Output: outputs/leaderboard/clean_daily.csv, clean_teams.csv
"""
import _setup  # noqa: F401

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.core import paths

sys.path.insert(0, str(Path(__file__).parent))
from compare_leaderboard import BIG, OUT, classify, load_state  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="lgbm_res_bag")
    ap.add_argument("--min-days", type=int, default=5, help="teams in the per-team table: clean days >= this")
    ap.add_argument("--top", type=int, default=10, help="top teams (by overall average) compared with all our methods")
    a = ap.parse_args()
    path = sorted((paths.DATA / "leaderboard").glob("state_*.json"))[-1]
    s, lb = load_state(path)
    ours = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "scores.csv", dtype={"date": str}).set_index("date")
    lb = lb[lb["date"].isin(ours.index[ours[a.method].notna()])].copy()
    pr = pd.read_csv(paths.OUTPUTS / "phase2_replay" / "predictions.csv", dtype={"date": str, "sid": str})
    pr = pr[pr["method"] == pr["method"].iloc[0]]
    rets = {d: g["r"].to_numpy() for d, g in pr.groupby("date")}
    m, us = ours["all_1"], ours[a.method]
    lb["category"] = [classify(x.score, m[x.date], rets[x.date])[0] for x in lb.itertuples()]
    lb["ours"] = lb["date"].map(us)

    rows = []
    for d, g in lb.groupby("date"):
        c = g[g["category"] == "neutral_ok"]
        rows.append(dict(date=d, teams=len(g), all_in=int((g["category"] == "all_in").sum()),
                         tilted=int((g["category"] == "tilted").sum()), clean=len(c), ours=us[d], m=m[d],
                         rank_all=1 + int((g["score"] > us[d]).sum()),
                         rank_clean=1 + int((c["score"] > us[d]).sum()),
                         beat_share_clean=float((c["score"] < us[d]).mean()) if len(c) else np.nan,
                         median_clean=c["score"].median()))
    daily = pd.DataFrame(rows).set_index("date")

    def per_team(sub):
        g = sub.groupby("team")
        t = pd.DataFrame({"days": g.size(), "their_avg": g["score"].mean(), "our_avg": g["ours"].mean(),
                          "we_beat_days": g.apply(lambda x: int((x["ours"] > x["score"]).sum()))})
        t["gap"] = t["our_avg"] - t["their_avg"]
        return t
    total = lb.groupby("team").agg(days=("date", "size"), all_in=("category", lambda c: int((c == "all_in").sum())),
                                   tilted=("category", lambda c: int((c == "tilted").sum())), avg_all=("score", "mean"))
    no_allin = per_team(lb[lb["category"] != "all_in"]).add_suffix("_no_allin")
    clean = per_team(lb[lb["category"] == "neutral_ok"]).add_suffix("_clean")
    calm_t = per_team(lb[(lb["category"] == "neutral_ok") & (lb["date"].map(m).abs() < BIG)]).add_suffix("_calm")
    teams = total.join(no_allin).join(clean).join(calm_t)
    teams = teams.sort_values("their_avg_clean", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT / "clean_daily.csv", encoding="utf-8-sig")
    teams.to_csv(OUT / "clean_teams.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    pd.set_option("display.unicode.east_asian_width", True)
    n_cat = lb["category"].value_counts().to_dict()
    print(f"{path.name}: {lb['date'].nunique()} sessions, {lb['team'].nunique()} teams, {len(lb)} team-days "
          f"({n_cat}); ours = {a.method} (replayed)\n")
    print(daily.round(4).to_string())
    print(f"\nOur daily rank among clean submissions: median {daily['rank_clean'].median():.0f} of a median "
          f"{daily['clean'].median():.0f}; we beat {daily['beat_share_clean'].mean():.0%} of them on an average day")
    calm = lb[(lb["category"] == "neutral_ok") & (lb["date"].map(m).abs() < BIG)]
    for name, sub in (("all-1s / all-0s days removed", lb[lb["category"] != "all_in"]),
                      ("all-in and tilted days removed", lb[lb["category"] == "neutral_ok"]),
                      (f"same, and big market days (|m| >= {BIG:.1%}) dropped", calm)):
        dlt = sub["ours"] - sub["score"]
        t = dlt.mean() / dlt.std() * np.sqrt(len(dlt))
        print(f"Pooled, {name}: {len(sub)} team-days, theirs {1e4 * sub['score'].mean():+.1f} bps, "
              f"ours {1e4 * sub['ours'].mean():+.1f} bps, gap {1e4 * dlt.mean():+.1f} (t {t:+.2f}), "
              f"we beat them on {(dlt > 0).mean():.0%}")
    big = teams[teams["days_clean"] >= a.min_days]
    print(f"\nTeams with {a.min_days}+ clean days ({len(big)}), sorted by their clean average (bps):")
    show = big[["days", "all_in", "tilted", "days_clean", "their_avg_clean", "our_avg_clean", "gap_clean",
                "we_beat_days_clean", "days_calm", "their_avg_calm", "our_avg_calm", "gap_calm"]].copy()
    for c in ("their_avg_clean", "our_avg_clean", "gap_clean", "their_avg_calm", "our_avg_calm", "gap_calm"):
        show[c] = 1e4 * show[c]
    print(show.round(1).to_string())
    print(f"\nWe are ahead of {(big['gap_clean'] > 0).sum()} of {len(big)} of these teams on their own clean days, "
          f"and of {(big['gap_calm'] > 0).sum()} of {big['gap_calm'].notna().sum()} on their clean calm days.")
    # ---- top teams vs every one of our methods, on the dates each team made no market bet
    methods = [c for c in ours.columns if c not in ("n", "best", "all_1", "all_0") and not c.endswith("_n_up")]
    allc = lb.copy()
    tot = allc.groupby("team")["score"].agg(["size", "mean"])
    top = tot[tot["size"] >= a.min_days].sort_values("mean", ascending=False).head(a.top).index
    rows, pooled = [], []
    for team in top:
        g = allc[allc["team"] == team]
        nb = g[g["category"] == "neutral_ok"]
        pooled.append(nb)
        rows.append(dict(team=team, days=len(g), bet_days=len(g) - len(nb), no_bet_days=len(nb),
                         dates=" ".join(nb["date"]), theirs=nb["score"].mean(),
                         **{k: ours.loc[nb["date"], k].mean() for k in methods}))
    tt = pd.DataFrame(rows).set_index("team")
    tt.to_csv(OUT / "top_teams_vs_methods.csv", encoding="utf-8-sig")
    P = pd.concat(pooled)
    order = sorted(methods, key=lambda k: -ours.loc[P["date"], k].mean())
    show = (1e4 * tt[["theirs"] + order]).round(1)
    show.insert(0, "no_bet_days", tt["no_bet_days"])
    show.insert(0, "bet_days", tt["bet_days"])
    print(f"\nTop {a.top} teams by overall average ({a.min_days}+ days): their score and each of our methods "
          f"on the dates they made no market bet (bps/day):")
    print(show.to_string())
    print(f"\nPooled over these {len(P)} team-days (dates weighted by how many top teams are compared on them):")
    th = P["score"].to_numpy()
    print(f"  top teams {1e4 * th.mean():+.1f} bps")
    for k in order:
        o = ours.loc[P["date"], k].to_numpy()
        d = o - th
        print(f"  {k:18s} {1e4 * o.mean():+6.1f} bps  gap {1e4 * d.mean():+6.1f} (t {d.mean() / d.std() * np.sqrt(len(d)):+.2f}), "
              f"ahead on {(d > 0).mean():.0%} of team-days")
    print(f"saved {OUT.relative_to(paths.ROOT)}/clean_daily.csv, clean_teams.csv, top_teams_vs_methods.csv")


if __name__ == "__main__":
    main()
