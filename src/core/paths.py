"""Every location in the repo, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

COURSE = ROOT / "course"                        # files from the course, never edited
PHASE1_TEMPLATE = COURSE / "sample_submission.csv"

DATA = ROOT / "data"
ORIGINAL = DATA / "original"                    # unzipped fin_pred_data.zip, never edited
LIVE = DATA / "live"                            # original + later trading days (what code reads)
RAW = DATA / "raw"                              # cached responses from data sources

OUTPUTS = ROOT / "outputs"
BACKTESTS = OUTPUTS / "backtests"               # <feature set>/<method>.pkl + results.csv
LOGS = OUTPUTS / "logs"

SUBMISSIONS = ROOT / "submissions"
PHASE1_OUT = SUBMISSIONS / "phase1"
PHASE2_OUT = SUBMISSIONS / "phase2"


def data_dir():
    """data/live/ if it has been built (scripts/update_data.py), else data/original/."""
    return LIVE if (LIVE / "info.json").exists() else ORIGINAL
