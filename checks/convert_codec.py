"""Purpose: Rewrite parquet datasets with another compression codec, verifying exact equality.
Usage:   .venv/bin/python -m checks.convert_codec                    # rewrite as uncompressed
         .venv/bin/python -m checks.convert_codec --codec snappy
         .venv/bin/python -m checks.convert_codec --synthetic        # also data/synthetic
         .venv/bin/python -m checks.convert_codec --check            # report codecs only
Reads:   data/original/*.parquet, and data/synthetic/*.parquet with --synthetic
         (folders follow SYNTHCLUST_DATA and SYNTHCLUST_ARM; see analyze/design.py).
Writes:  Rewrites matching parquet files in place atomically unless --check is passed.
"""
import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

import analyze  # pins one thread per process before Arrow loads
import pyarrow.parquet as pq

from analyze.design import ORIGINAL_DIR, SYNTHETIC_DIR


def codecs_of(path: Path) -> set[str]:
    """Return the set of compression codec names across all row groups and columns."""
    md = pq.ParquetFile(path).metadata
    return {
        md.row_group(r).column(c).compression
        for r in range(md.num_row_groups)
        for c in range(md.num_columns)
    }


def convert(path: Path, codec: str) -> bool:
    """Rewrite one parquet file in codec and verify exact content; return True if changed."""
    write_as = "none" if codec in ("uncompressed", "none") else codec
    target = "UNCOMPRESSED" if write_as == "none" else codec.upper()
    table = pq.read_table(path)
    if codecs_of(path) == {target}:
        return False

    fd, tmp_name = tempfile.mkstemp(suffix=".parquet", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        pq.write_table(table, tmp, compression=write_as)
        check = pq.read_table(tmp)
        if check.num_rows != table.num_rows or check.schema != table.schema:
            raise RuntimeError(f"verification failed for {path.name}")
        if not check.equals(table):
            raise RuntimeError(f"content differs after rewrite: {path.name}")
        shutil.move(str(tmp), str(path))
    finally:
        tmp.unlink(missing_ok=True)
    return True


def process_dir(folder: Path, codec: str, check_only: bool) -> None:
    """Inspect or convert every parquet file in folder."""
    files = sorted(folder.glob("*.parquet"))
    if not files:
        print(f"{folder}: no parquet files")
        return
    if check_only:
        seen: dict[str, int] = {}
        for path in files:
            for name in codecs_of(path):
                seen[name] = seen.get(name, 0) + 1
        print(f"{folder}: {len(files)} files, codecs {seen}")
        return

    changed = 0
    for idx, path in enumerate(files, 1):
        if convert(path, codec):
            changed += 1
        if idx % 500 == 0 or idx == len(files):
            print(f"  {folder.name}: {idx}/{len(files)}", flush=True)
    print(f"{folder}: {changed} of {len(files)} rewritten as {codec}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codec", default="uncompressed",
                    choices=["uncompressed", "none", "snappy", "gzip", "zstd"])
    ap.add_argument("--check", action="store_true",
                    help="report current codecs and exit")
    ap.add_argument("--synthetic", action="store_true",
                    help="also convert data/synthetic (slow: many files)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    # 1. Parse command-line options.
    args = parse_args(argv)
    dirs = [ORIGINAL_DIR] + ([SYNTHETIC_DIR] if args.synthetic else [])

    # 2. Inspect or rewrite each selected dataset directory.
    for folder in dirs:
        process_dir(folder, args.codec, args.check)

    # 3. Print verification hint after rewriting files.
    if not args.check:
        print("\nDone. Verify from R:")
        print("  Rscript checks/timing.R")
    return 0


if __name__ == "__main__":
    sys.exit(main())
