"""Unpack the course data zip into data/original/ (first step after cloning the repo).

Download fin_pred_data.zip from the competition site (dashboard -> Training data) into course/, then:

    python scripts/unpack_course_zip.py [--zip course/fin_pred_data.zip] [--out data/original]

The zip's files sit under a top folder data/ (data/info.json, data/market/<id>.csv, data/global/...);
they are written to data/original/info.json, data/original/market/... Existing files are left alone
unless --force.
"""
import _setup  # noqa: F401

import argparse
import zipfile
from pathlib import Path

from src.core import paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=str(paths.ROOT / "course" / "fin_pred_data.zip"))
    ap.add_argument("--out", default=str(paths.ORIGINAL))
    ap.add_argument("--force", action="store_true", help="overwrite files that already exist")
    a = ap.parse_args()
    out = Path(a.out)
    if not Path(a.zip).exists():
        raise SystemExit(f"{a.zip} not found: download fin_pred_data.zip from the competition site into course/")
    written = kept = 0
    with zipfile.ZipFile(a.zip) as z:
        for name in z.namelist():
            if name.endswith("/"):
                continue
            rel = name.split("/", 1)[1] if name.startswith("data/") else name
            dest = out / rel
            if dest.exists() and not a.force:
                kept += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(name))
            written += 1
    print(f"{out}: wrote {written} files, kept {kept} existing")


if __name__ == "__main__":
    main()
