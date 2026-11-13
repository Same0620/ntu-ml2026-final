"""Expansion experiment: do more (and weaker) factors help prediction?

1. `candidates`: collect every stock-level formula already offered to a report-vintage pool
   (all miners, from data/factors/report*/mining_log.csv) plus, with --phoenix, every candidate
   a fresh Phoenix run accepts locally (its own train + inner-validation checks) on the hand
   pool -> outputs/experiments/expand/candidates.csv (deduplicated by canonical formula).
2. `build LEVEL`: copy the official report pool to report_expand_<LEVEL> and admit the
   candidates with scripts/mine.py's replay miner under that level's rules (one frozen batch,
   best search fitness first).
3. Backtests: python scripts/backtest.py fridge_report_expand_<LEVEL> flgbm_bag_report_expand_<LEVEL>
   --start 2024-01 --through 2026-10 (2024 onward is clean for the report vintage).

Levels (fixed before looking at any test number):
  official   Bonferroni cut (~4.7), validation incremental t >= 2, |rho| < 0.80  (current pools)
  moderate   cut 3.0, validation t >= 1, |rho| < 0.80, joint R2 < 0.70
  loose      cut 2.0, validation incremental IC > 0, |rho| < 0.90, joint R2 < 0.85,
             up to 150 stock factors, 30 per primary field
  internship Phoenix candidates only, admitted by the internship archive's rule: standalone
             mining IC >= 0.03, same sign on the 50 scored stocks and in validation,
             |rho| < 0.60 with every pool member, best standalone ICIR first, up to 60 stock factors
"""
import _setup  # noqa: F401

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.core import formula as fx
from src.core import paths
from src.core.factors import ROOT as FACTORS, FactorStore, kind_of

OUT = paths.OUTPUTS / "experiments" / "expand"
LEVELS = {
    "moderate": ["fixed_t=3.0", "valid_t=1.0"],
    "loose": ["fixed_t=2.0", "valid_t=0.0", "corr_threshold=0.9", "r2_threshold=0.85",
              "max_stock_pool=150", "max_per_field=30"],
    "internship": ["mode=standalone", "standalone_min_ic=0.03", "corr_threshold=0.6", "max_stock_pool=60"],
}
ONLY = {"internship": "phoenix"}     # level -> restrict the candidates to one miner


def phoenix_dump(pool="report_h2h_base"):
    """Every locally accepted Phoenix candidate on `pool` (a report-vintage pool)."""
    from src.miners.phoenix import translate
    from src.miners.phoenix.miner import PhoenixMiner
    store = FactorStore(vintage=pool)
    m = PhoenixMiner(verbose=False, finalists="phoenix")
    m.run(store)
    rows = []
    for cid, r in m.engine.records.items():
        if r["status"] != "accepted":
            continue
        try:
            text = translate.to_formula(r["candidate"].scored_ast)
        except Exception:
            continue
        rows.append(dict(name=f"phx_L{r['candidate'].layer}_{cid[:8]}", formula=text, miner="phoenix",
                         description=f"Phoenix locally accepted, layer {r['candidate'].layer}, "
                                     f"search fitness {float(r['optimization_score']):.4f}"))
    print(f"phoenix: {len(rows)} locally accepted candidates ({m.n_tried} formulas computed)")
    return pd.DataFrame(rows)


def candidates(with_phoenix):
    logs = []
    for f in glob.glob(str(FACTORS / "report*" / "mining_log.csv")):
        d = pd.read_csv(f, keep_default_na=False)
        d = d[d["kind"] == "stock"].assign(description=lambda x: "admission log of " + Path(f).parent.name)
        logs.append(d[["name", "formula", "miner", "description"]])
    c = pd.concat(logs, ignore_index=True)
    if with_phoenix:
        c = pd.concat([c, phoenix_dump()], ignore_index=True)
    c["canon"] = [fx.canonical(t) for t in c["formula"]]
    c = c.drop_duplicates("canon")
    c["name"] = [n if n.startswith(m) else f"{m}_{n}" for n, m in zip(c["name"], c["miner"])]
    OUT.mkdir(parents=True, exist_ok=True)
    c.drop(columns="canon").to_csv(OUT / "candidates.csv", index=False)
    print(f"{len(c)} distinct stock candidates -> {OUT.relative_to(paths.ROOT)}/candidates.csv; "
          f"by miner {c['miner'].value_counts().to_dict()}")


def build(level):
    name = f"report_expand_{level}"
    shutil.rmtree(FACTORS / name, ignore_errors=True)
    shutil.copytree(FACTORS / "report", FACTORS / name)
    src = OUT / "candidates.csv"
    if level in ONLY:
        c = pd.read_csv(src, keep_default_na=False)
        src = OUT / f"candidates_{ONLY[level]}.csv"
        c[c["miner"] == ONLY[level]].to_csv(src, index=False)
    env = dict(os.environ, REPLAY_CANDIDATES=str(src))
    log = OUT / f"build_{level}.log"
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "-u", "-W", "ignore", str(Path(__file__).parent / "mine.py"), "replay",
                            "--vintage", name, "--set"] + LEVELS[level], stdout=f, stderr=subprocess.STDOUT,
                           cwd=paths.ROOT, env=env)
    print(f"{level}: exit {r.returncode}; see {log.relative_to(paths.ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["candidates", "build"])
    ap.add_argument("level", nargs="?", choices=list(LEVELS))
    ap.add_argument("--phoenix", action="store_true", help="add a fresh Phoenix run's locally accepted candidates")
    a = ap.parse_args()
    candidates(a.phoenix) if a.command == "candidates" else build(a.level)


if __name__ == "__main__":
    main()
