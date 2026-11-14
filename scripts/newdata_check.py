"""Do the new raw fields (F0041-F0079) carry information beyond the model? Fable's
pre-registered protocol: outputs/experiments/newdata/notes.md (written before the data existed).

    python scripts/newdata_check.py integrity     # checks that do not look at returns (run first)
    python scripts/newdata_check.py test --pool report_resid

integrity (notes 2.6): coverage per field and month, TWSE and TPEx apart; identities
  (gross buy - sell = the old net fields, margin / short / lending balance = previous + flows,
  bid <= raw close <= ask, day-trade shares <= volume); distinct dt_flag marks.
test (notes 2.2-2.4), on 2021-2023 only, residualized on {F0099, the pool's control set}:
  P1   ridge over the 46 library columns fitted on 2021-22 (penalty by leave-one-quarter-out
       in {10, 100, 1000, 10000}); pass iff 2023 IC beyond control >= 0.02, NW t >= 2.5, and
       paired t >= 2 against the feature-rank composite (same pipeline).
  P2   fit-free composite: mean of sign x rank with the library's signs; excess
       E = R - b_year x S per day (b from the feature columns per year); pass iff pooled
       E >= 0.015, NW t >= 2.5, E > 0 in each of 2021, 2022, 2023.
  newraw  the 38 fields, normalized as fixed in notes 2.4, ridge as P1 (diagnostic only).
  Outcome: pass (P1 or P2) / fail (P1 IC < 0.01 or not above the null arm's estimate, AND
  P2 E < 0.0075) / unresolved (anything else). Controls are reported beside, never inside.
Output: outputs/experiments/newdata/integrity.txt, test.json, test_columns.csv
"""
import _setup  # noqa: F401

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.core import paths
from src.core.factors import FactorStore, daily_corr, zrank

sys.path.insert(0, str(Path(__file__).parent))
from residual_check import Beyond, nw_t, wide  # noqa: E402

OUT = paths.OUTPUTS / "experiments" / "newdata"
YEARS = (2021, 2022, 2023)
ALPHAS = (10, 100, 1000, 10000)


def raw_group():
    """The 38 raw fields, normalized as fixed in notes 2.4."""
    out = {"F0041": "fill0(F0041)", "F0042": "F0042 / F0005"}
    out.update({f: f"{f} / F0007" for f in ("F0043", "F0044")})
    daily = ["F0045", "F0046", "F0047", "F0050", "F0051", "F0052", "F0055", "F0056", "F0057", "F0058"] \
        + [f"F{i:04d}" for i in range(61, 72)]
    out.update({f: f"{f} / F0005" for f in daily})
    out.update({f: f"{f} / ts_mean(F0005, 20)" for f in ("F0048", "F0049", "F0053", "F0054", "F0059", "F0060",
                                                          "F0073", "F0075")})
    out.update({f: f"{f} / F0079 - 1" for f in ("F0072", "F0074")})
    out.update({f: f for f in ("F0076", "F0077", "F0078")})
    return dict(sorted(out.items()))


# ------------------------------------------------------------------ integrity (no returns)
def integrity():
    from src.core.fields import Fields
    f = Fields()
    if not f._extra:
        raise SystemExit("data/live/extra/ missing or incomplete: run scripts/backfill_extra.py parse")
    meta = pd.read_csv(paths.LIVE / "meta" / "stocks.csv", dtype=str).set_index("sid")
    otc = [s for s in f.sids if meta.loc[str(s), "exchange"] == "TPEx"]
    lines = []
    raw = {c: f._extra[c] for c in f._extra}                   # unshifted, by the day described
    stock = f._stock
    groups = {"TWSE": [s for s in f.sids if s not in otc], "TPEx": otc}
    lines.append("coverage (share of stock-days with a value, 2020-2026), by exchange:")
    cov = pd.DataFrame({g: {c: float(raw[c][ss].notna().to_numpy().mean()) for c in raw} for g, ss in groups.items()})
    lines.append(cov.round(3).to_string())
    by_month = pd.DataFrame({c: raw[c].notna().mean(axis=1).groupby(raw[c].index.to_period("M")).mean() for c in raw})
    gaps = by_month[(by_month < 0.5).any(axis=1)]
    lines.append(f"\nmonths where some field covers < 50% of the stocks: {len(gaps)}")
    if len(gaps):
        lines.append(gaps.loc[:, (gaps < 0.5).any()].round(2).to_string())

    def share_ok(a, b, tol=0.5):
        ok = (a - b).abs() <= tol
        both = a.notna() & b.notna()
        # (a DataFrame indexed by a boolean DataFrame keeps its shape with NaN, so combine the masks instead)
        return {g: float((ok[ss] & both[ss]).to_numpy().sum() / max(both[ss].to_numpy().sum(), 1)) for g, ss in groups.items()}
    lines.append("\nidentities (share of stock-days where it holds):")
    old = {"foreign_net": "foreign_buy foreign_sell", "trust_net": "trust_buy trust_sell",
           "dealer_self_net": "dself_buy dself_sell", "dealer_hedge_net": "dhedge_buy dhedge_sell"}
    for net, pair in old.items():
        b, s = pair.split()
        lines.append(f"  {b} - {s} = {net}: {share_ok(raw[b] - raw[s], stock[net])}")
    lines.append(f"  fdealer_buy - fdealer_sell = fdealer_net: {share_ok(raw['fdealer_buy'] - raw['fdealer_sell'], raw['fdealer_net'])}")
    mg = raw["mg_bal"].shift(1) + raw["mg_buy"] - raw["mg_sell"] - raw["mg_repay"]
    lines.append(f"  margin balance = previous + buy - sell - repay: {share_ok(mg, raw['mg_bal'], 1000.5)}")
    ss_ = raw["ss_bal"].shift(1) + raw["ss_sell"] - raw["ss_cover"] - raw["ss_repay"]
    lines.append(f"  short balance = previous + sell - cover - repay: {share_ok(ss_, raw['ss_bal'], 1000.5)}")
    sb = raw["sbl_bal"].shift(1) + raw["sbl_sell"] - raw["sbl_return"] + raw["sbl_adj"]
    lines.append(f"  lending balance = previous + sell - return + adjustment: {share_ok(sb, raw['sbl_bal'], 0.5)}")
    for name, cond in [("bid <= raw close <= ask", (raw["bid_px"] <= raw["raw_close"] + 1e-9) & (raw["raw_close"] <= raw["ask_px"] + 1e-9)),
                       ("day-trade shares <= volume", raw["dt_shares"] <= stock["volume"] + 0.5),
                       ("(dt buy + dt sell) / 2 <= value", (raw["dt_buy_value"] + raw["dt_sell_value"]) / 2 <= stock["turnover"] + 1)]:
        both = cond.copy()
        lines.append(f"  {name}: " + str({g: float(both[ss].to_numpy().mean()) for g, ss in groups.items()}))
    raw_adj = (raw["raw_close"] / stock["close"])
    lines.append(f"\n  raw close / adjusted close: median {float(np.nanmedian(raw_adj.to_numpy())):.3f}")
    flag = raw["dt_flag"]
    lines.append(f"  dt_flag: share of stock-days flagged {float(np.nanmean(flag.to_numpy())):.3f}")
    lines.append(f"  empty book side at the close: bid NaN {float(raw['bid_px'].isna().to_numpy().mean()):.3f}, "
                 f"ask NaN {float(raw['ask_px'].isna().to_numpy().mean()):.3f}, "
                 f"bid 0 {float((raw['bid_px'] == 0).to_numpy().mean()):.3f}")
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "integrity.txt").write_text(text, encoding="utf-8")
    print(text)


# ------------------------------------------------------------------ the pre-registered test
def ridge_composite(ev, Zs, fit_rows, quarters):
    """Ridge of the target ranks on residualized column ranks, penalty by leave-one-quarter-out."""
    Z = np.stack(Zs, axis=2)
    ok = fit_rows[:, None] & ev.tv & (Z != 0).any(axis=2)
    best, score = None, -np.inf
    for a in ALPHAS:
        ics = []
        for q in np.unique(quarters[fit_rows]):
            tr = ok & (quarters != q)[:, None]
            te = ok & (quarters == q)[:, None]
            w = Ridge(alpha=a, fit_intercept=False).fit(Z[tr], ev.tz[tr]).coef_
            pred = np.where(te, np.tensordot(Z, w, axes=([2], [0])), 0)
            sd = np.sqrt((pred ** 2).sum(axis=1) / np.maximum(te.sum(axis=1), 1))
            pz = np.where(te, pred / np.where(sd > 0, sd, np.nan)[:, None], 0)
            ics.append(np.nanmean(daily_corr(np.nan_to_num(pz), te, ev.tz, ev.tv)))
        if np.nanmean(ics) > score:
            best, score = a, np.nanmean(ics)
    w = Ridge(alpha=best, fit_intercept=False).fit(Z[ok], ev.tz[ok]).coef_
    return w, best


def test(pool):
    lib = pd.read_csv(OUT / "hypotheses.csv")
    store = FactorStore(vintage=pool)
    if store.control is None:
        raise SystemExit(f"{pool} has no control")
    idx = store.r.index
    rows = np.asarray((idx >= "2021-01-01") & (idx <= "2023-12-31"))
    d = idx[rows]
    yr = np.asarray(d.year)
    mine, val = np.isin(yr, (2021, 2022)), yr == 2023
    quarters = np.asarray(d.to_period("Q").astype(str))
    ev = Beyond(store, rows)
    print(f"baselines: F0099 + control + {list(store.extra_controls)}")

    # redundancy slope per year from the feature columns (same construction as residual_check E1)
    from src.core.data import has_us_daily, load_info
    from src.core.panels import build_panel
    data = paths.data_dir()
    df, feats = build_panel("features", data, load_info(data)["Top100@Y"], fresh_us=has_us_daily(data))
    S, R = {y: [] for y in YEARS}, {y: [] for y in YEARS}
    feat_frames = []
    for c in feats:
        w_ = wide(df, c, store)
        z, v, s, r = ev(w_)
        if not np.isfinite(s[mine]).sum() > 100:
            continue
        if np.nanmean(s[mine]) < 0:
            w_ = -w_
            z, v, s, r = ev(w_)
        feat_frames.append((c, w_))
        for y in YEARS:
            S[y].append(np.nanmean(s[yr == y]))
            R[y].append(np.nanmean(r[yr == y]))
    del df
    b = {y: float(np.dot(R[y], S[y]) / np.dot(S[y], S[y])) for y in YEARS}
    print("redundancy slope b by year:", {y: round(v, 3) for y, v in b.items()})

    def columns(items):
        """name -> (oriented frame, residualized z on rows, raw z on all rows)"""
        out = {}
        for name, formula, sign in items:
            f = store.compute(formula) if isinstance(formula, str) else formula
            f = f * sign
            z, v = zrank(f)
            rz, rv = ev.resid(z[rows], v[rows])
            out[name] = (f, rz, z)
        return out

    def composite_stats(raw_z_list, weights):
        comp = np.tensordot(np.stack(raw_z_list, axis=2), weights, axes=([2], [0]))
        frame = pd.DataFrame(comp, index=idx, columns=store.r.columns).where(comp != 0)
        _, _, s, r = ev(frame)
        return s, r

    recs = []
    lib_items = [(r.name, r.formula, int(r.sign)) for r in lib.itertuples() if r.family != "control"]
    ctl_items = [(r.name, r.formula, int(r.sign)) for r in lib.itertuples() if r.family == "control"]
    raw_items = [(k, v, 1) for k, v in raw_group().items()]
    groups = {"newdata": columns(lib_items), "newraw": columns(raw_items), "features": None}
    # mining-period sign for the raw group and features (no pre-registered sign)
    feat_cols = {}
    for c, w_ in feat_frames:
        z, v = zrank(w_)
        rz, rv = ev.resid(z[rows], v[rows])
        feat_cols[c] = (w_, rz, z)
    groups["features"] = feat_cols
    raw_cols = {}
    for k, (f, rz, z) in groups["newraw"].items():      # oriented on 2021-22 (only for the report;
        _, _, s, _ = ev(f)                                # the ridge learns signs itself)
        sign = -1 if np.nanmean(s[mine]) < 0 else 1
        raw_cols[k] = (f * sign, rz * sign, z * sign)
    groups["newraw"] = raw_cols
    controls = columns(ctl_items)

    series, res = {}, {}
    for g in ("features", "newdata", "newraw"):
        cols = groups[g]
        w, alpha = ridge_composite(ev, [c[1] for c in cols.values()], mine, quarters)
        s, r = composite_stats([c[2] for c in cols.values()], w)
        series[g] = r
        res[g] = dict(P1_alpha=alpha, P1_R_2023=float(np.nanmean(r[val])), P1_t_2023=nw_t(r[val]))
    for g in ("newdata", "newraw"):
        diff = series[g] - series["features"]
        res[g]["P1_vs_features_2023"] = float(np.nanmean(diff[val]))
        res[g]["P1_paired_t"] = nw_t(diff[val])
        res[g]["P1_pass"] = bool(res[g]["P1_R_2023"] >= 0.02 and res[g]["P1_t_2023"] >= 2.5 and res[g]["P1_paired_t"] >= 2)
    # P2: fit-free composite with the pre-registered signs
    cols = groups["newdata"]
    s, r = composite_stats([c[2] for c in cols.values()], np.ones(len(cols)) / len(cols))
    E = np.array([r[i] - b[yr[i]] * s[i] if yr[i] in b else np.nan for i in range(len(r))])
    res["newdata"].update(P2_E_pooled=float(np.nanmean(E)), P2_t=nw_t(E),
                          P2_E_by_year={int(y): float(np.nanmean(E[yr == y])) for y in YEARS},
                          P2_S=float(np.nanmean(s)), P2_R=float(np.nanmean(r)))
    p2 = res["newdata"]
    p2["P2_pass"] = bool(p2["P2_E_pooled"] >= 0.015 and p2["P2_t"] >= 2.5 and all(v > 0 for v in p2["P2_E_by_year"].values()))
    p1_fail = p2["P1_R_2023"] < 0.01 or p2["P1_R_2023"] <= res["features"]["P1_R_2023"]
    outcome = "pass" if (p2["P1_pass"] or p2["P2_pass"]) else ("fail" if p1_fail and p2["P2_E_pooled"] < 0.0075 else "unresolved")
    res["outcome"] = outcome
    res["redundancy_b"] = b

    # per column (for the report): S, R, E on 2021-22 and 2023, by family; controls beside
    fam = dict(zip(lib["name"], lib["family"]))
    for g, cols in (("newdata", groups["newdata"]), ("control", controls), ("newraw", groups["newraw"])):
        for name, (f, rz, z) in cols.items():
            _, _, s, r = ev(f)
            recs.append(dict(group=g, family=fam.get(name, g), name=name,
                             S_2122=np.nanmean(s[mine]), R_2122=np.nanmean(r[mine]),
                             S_2023=np.nanmean(s[val]), R_2023=np.nanmean(r[val]),
                             E_2023=np.nanmean(r[val]) - b[2023] * np.nanmean(s[val])))
    cols_df = pd.DataFrame(recs)
    cols_df.to_csv(OUT / "test_columns.csv", index=False)
    (OUT / "test.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 200)
    print(cols_df.groupby(["group", "family"])[["S_2122", "R_2122", "S_2023", "R_2023", "E_2023"]].mean().round(4).to_string())
    print(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["integrity", "test"])
    ap.add_argument("--pool", default="report_resid")
    a = ap.parse_args()
    integrity() if a.command == "integrity" else test(a.pool)


if __name__ == "__main__":
    main()
