"""Run factor miners and send their proposals through the admission gate as ONE frozen batch.

Every miner searches against the same pool (as it stands when the run starts). All proposals
are then ranked by the gate-aligned mining-period fitness (FactorStore.search_fitness; ties:
fewer nodes, then formula hash) and offered to the pool best-first, so the pool does not
depend on which miner ran first and a weaker duplicate never blocks a stronger one.

The significance cut counts every formula the batch's miners have evaluated in this pool,
including earlier runs and dry runs (data/factors/<pool>/mining_runs.csv).

Usage:
    python scripts/mine.py hand --vintage report             # the hand library, report pool
    python scripts/mine.py gp fable phoenix --vintage report # several miners, one batch
    python scripts/mine.py gp --vintage report_gp --budget 1500
                                       # a separate experiment pool (name = <vintage>_<anything>)
    python scripts/mine.py gp --vintage report --dry-run      # show decisions, change no pool
    python scripts/mine.py hand --set corr_threshold=0.7      # change admission rules for a run
    python scripts/mine.py --list
"""
import _setup  # noqa: F401

import argparse
import datetime as dt
import hashlib
import time

import numpy as np
import pandas as pd

from src.core import formula as fx
from src.core import registry
from src.core.factors import FactorStore, kind_of, pool_vintage, policy_from


def patient(fn, *a, tries=30, **k):
    """Run fn; on MemoryError (machine full, often because of other programs) wait a minute and
    retry instead of skipping the candidate or crashing the run."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except MemoryError:
            if i == tries - 1:
                raise
            print(f"  out of memory; waiting 60 s and retrying ({i + 1}/{tries})", flush=True)
            time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("miners", nargs="*")
    ap.add_argument("--budget", type=int, default=None, help="per miner (meaning depends on the miner)")
    ap.add_argument("--vintage", default="live", help="pool: live, report, or <vintage>_<name> for experiments")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="override admission rules, e.g. --set corr_threshold=0.7 "
                         "(fields: AdmissionPolicy in src/core/factors.py)")
    ap.add_argument("--param", nargs="*", default=[], metavar="KEY=VALUE",
                    help="miner settings, e.g. --param seed=1 population=300 (numbers only)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    params = {k: (int(v) if v.lstrip("-").isdigit() else float(v))
              for k, _, v in (x.partition("=") for x in args.param)}
    if args.list or not args.miners:
        print("miners:", ", ".join(registry.miner_names()))
        return
    pool_vintage(args.vintage)   # validates the name

    t0 = time.time()
    store = FactorStore(vintage=args.vintage, policy=policy_from(args.set))
    print(f"pool {args.vintage}: {len(store.pool())} factors; rules: corr {store.policy.corr_threshold}"
          + (f" (changed: {', '.join(args.set)})" if args.set else ""))
    batch, tried = [], {}
    for name in args.miners:
        miner = registry.get_miner(name, **params)
        props = miner.run(store, budget=args.budget)
        tried[name] = max(len(props), int(getattr(miner, "n_tried", 0)))
        batch += [dict(p, miner=name) for p in props]
        print(f"{name}: {len(props)} proposals, {tried[name]} formulas evaluated ({time.time() - t0:.0f}s)")

    scored = []
    keep = len(batch) <= 300     # large batches: recompute values at admission instead of holding
    def score(p):
        v = store.compute(p["formula"])
        if kind_of(v) == "market":
            return v, 100 * abs(store.evaluate(v).get("ic_train") or 0)
        if store.policy.mode == "standalone":             # internship-style: rank by standalone ICIR
            return v, 100 * abs(store.evaluate(v).get("icir_train") or 0)
        return v, store.search_fitness(fx.canonical(p["formula"]), v)

    for p in batch:              # them all in memory (~1.3 MB per candidate)
        try:
            v, f = patient(score, p)
            scored.append((-f if np.isfinite(f) else np.inf, fx.size(p["formula"]),
                           hashlib.sha1(p["formula"].encode()).hexdigest(), p, v if keep else None))
        except Exception as e:  # a bad formula should not stop the run
            print(f"  skipped {p['name']} ({p['miner']}): {e}")
    scored.sort(key=lambda x: x[:3])
    n_trials = sum(store.trials(m) + tried[m] for m in tried)
    print(f"scored {len(scored)} ({time.time() - t0:.0f}s); admitting best first; "
          f"formulas evaluated by these miners in this pool: {n_trials}")

    rows = []
    for _, _, _, p, v in scored:
        decision, m = patient(store.admit, p["formula"], p["name"], p.get("description", ""), origin=p["miner"],
                              miner=p["miner"], values=v, log=not args.dry_run, n_trials=n_trials)
        rows.append(dict(miner=p["miner"], name=p["name"], kind=m.get("kind"), ic_train=m.get("ic_train"),
                         ic_valid=m.get("ic_valid"), inc_t=m.get("inc_t_train"), inc_t_valid=m.get("inc_t_valid"),
                         perm_z=m.get("perm_z"), max_corr=m.get("max_corr"), decision=decision))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 80)
    if len(res):
        print(res.round(4).to_string(index=False))
    admitted = res["decision"].str.startswith(("added", "replaced")) if len(res) else pd.Series(dtype=bool)
    print(f"\n{int(admitted.sum())} of {len(res)} admitted "
          + (str(res[admitted].groupby("miner").size().to_dict()) if admitted.any() else "")
          + f"; pool now {len(store.pool())} factors ({len(store.pool('stock'))} stock, "
          f"{len(store.pool('market'))} market-wide)")

    runs = store.dir / "mining_runs.csv"     # recorded for dry runs too: previews are searches as well
    store.dir.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([dict(time=dt.datetime.now().isoformat(timespec="seconds"), miner=m, n_tried=n,
                             proposals=int((res["miner"] == m).sum()) if len(res) else 0,
                             admitted=int(admitted[res["miner"] == m].sum()) if len(res) else 0,
                             budget=args.budget, rules=" ".join(args.set), params=" ".join(args.param),
                             dry_run=args.dry_run)
                        for m, n in tried.items()])
    if runs.exists() and list(pd.read_csv(runs, nrows=0).columns) != list(new.columns):
        # columns changed since the file was started: rewrite it whole so every row parses
        new = pd.concat([pd.read_csv(runs), new], ignore_index=True)[list(new.columns)]
        new.to_csv(runs, index=False)
    else:
        new.to_csv(runs, mode="a", header=not runs.exists(), index=False)
    if args.dry_run:
        print("dry run: no pool changes (the search size was recorded in mining_runs.csv)")
        return
    store.build(write_values=args.vintage in ("live", "report"))   # experiment pools: registry only
    print(f"saved data/factors/{args.vintage}/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
