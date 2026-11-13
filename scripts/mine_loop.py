"""Keep mining in the background: one scripts/mine.py batch after another, new seed each time.

- Phoenix only when the GPU is idle (no other GPU process, utilization < 10%); otherwise the
  round runs GP, which needs only the CPU.
- Below-normal process priority, so the machine stays usable.
- Pauses 05:00-09:30 local (Taiwan) time: the Phase 2 file is made in that window and must not
  compete for the CPU.
- Waits until >= 6 GB of memory can be committed (other programs on this machine come first).
- Stops when outputs/mining/STOP exists (create it to stop after the current round).
- Every round is an ordinary mine.py run: it is logged in the pool's mining_runs.csv and
  mining_log.csv, so the trial count and every decision stay on record.

Usage:
    python scripts/mine_loop.py --pools report_expand_internship live_expand_internship \\
        --set mode=standalone standalone_min_ic=0.03 corr_threshold=0.6 max_stock_pool=60
State (next seed per miner): outputs/mining/loop_state.json; log: outputs/mining/loop.log.
"""
import _setup  # noqa: F401

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

from src.core import paths

sys.path.insert(0, str(Path(__file__).parent))
from _memwait import free_commit_gb  # noqa: E402

OUT = paths.OUTPUTS / "mining"
STOP = OUT / "STOP"
STATE = OUT / "loop_state.json"
PAUSE = (dt.time(5, 0), dt.time(9, 30))
LOW = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def log(msg):
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(OUT / "loop.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def gpu_free():
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
        util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return not apps and bool(util) and max(int(u) for u in util) < 10
    except Exception:
        return False


def paused(now=None):
    t = (now or dt.datetime.now()).time()
    return PAUSE[0] <= t < PAUSE[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", nargs="+", required=True, help="pools to grow, mined in turn")
    ap.add_argument("--miners", nargs="+", default=["phoenix", "gp"], help="rotation (phoenix needs an idle GPU)")
    ap.add_argument("--set", nargs="*", default=[], help="admission rules, passed to mine.py --set")
    ap.add_argument("--phoenix-params", nargs="*", default=[], help="extra --param KEY=VALUE for phoenix")
    ap.add_argument("--gp-budget", type=int, default=1500)
    ap.add_argument("--max-rounds", type=int, default=0, help="0 = until STOP")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    rnd = 0
    log(f"start: pools {a.pools}, miners {a.miners}, rules {a.set}")
    while not STOP.exists() and (not a.max_rounds or rnd < a.max_rounds):
        if paused() or free_commit_gb() < 6:
            time.sleep(300)
            continue
        miner = a.miners[rnd % len(a.miners)]
        if miner == "phoenix" and not gpu_free():
            miner = "gp"                         # GPU busy: this round uses the CPU only
        pool = a.pools[rnd % len(a.pools)]
        key = f"{pool}:{miner}"
        seed = state.get(key, 100)               # seeds below 100 were used by the experiments
        cmd = [sys.executable, "-u", "-W", "ignore", str(Path(__file__).parent / "mine.py"), miner,
               "--vintage", pool, "--param", f"seed={seed}"]
        if miner == "phoenix":
            cmd += a.phoenix_params
        else:
            cmd += ["--budget", str(a.gp_budget)]
        if a.set:
            cmd += ["--set"] + a.set
        rlog = OUT / f"{pool}_{miner}_s{seed}.log"
        t0 = time.time()
        with open(rlog, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=paths.ROOT, creationflags=LOW)
        tail = [x for x in rlog.read_text(encoding="utf-8", errors="replace").splitlines() if "admitted" in x]
        log(f"round {rnd}: {miner} seed {seed} on {pool}: exit {r.returncode}, {time.time() - t0:.0f}s; "
            f"{tail[-1].strip() if tail else 'no admission line'}")
        state[key] = seed + 1
        STATE.write_text(json.dumps(state, indent=1))
        rnd += 1
    log("stopped" + (" (STOP file)" if STOP.exists() else ""))


if __name__ == "__main__":
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    main()
