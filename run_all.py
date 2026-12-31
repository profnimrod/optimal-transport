#!/usr/bin/env python3
"""Run the programs of the book, and compare what they write with the published files.

    python run_all.py              run every program, in order (about a quarter of an hour, most of it Lesson 21)
    python run_all.py 7 8          only Lessons 7 and 8
    python run_all.py --check      run in a temporary copy and report every file that differs
                                   from the one published here; nothing in this folder changes

--check can be combined with lesson numbers. With the versions in requirements.txt no file
should differ. With other versions some may, and the networks of Lessons 20 and 21 will
differ in detail: compare averages over several seeds (see Appendix D). For checks by an independent
route, run  python sim/checks.py
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def programs(root, lessons):
    found = sorted((root / "sim").glob("l[0-9][0-9]*_*.py"))
    chosen = [p for p in found if not lessons or int(p.name[1:3]) in lessons]
    # the table of seeds and versions reads what all the other programs wrote
    return chosen if lessons else chosen + [root / "sim" / "title_motif.py", root / "sim" / "repro_table.py"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lessons", nargs="*", type=int, help="lesson numbers, 1 to 24")
    ap.add_argument("--check", action="store_true", help="compare with the published files")
    args = ap.parse_args()
    root, tmp = HERE, None
    if args.check:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        for d in ("sim", "code", "data"):
            shutil.copytree(HERE / d, root / d, ignore=shutil.ignore_patterns("__pycache__"))
    todo = programs(root, set(args.lessons))
    if not todo:
        sys.exit("no program for that lesson")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}      # the programs import sim/otutil.py
    env["PYTHONPATH"] = str(root / "sim")
    failed = []
    for p in todo:
        t0 = time.time()
        done = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, env=env)
        print(f"{p.name:32s} {'ok' if done.returncode == 0 else 'FAILED':7s}{time.time() - t0:6.0f} s", flush=True)
        if done.returncode:
            failed.append(p.name)
            print(done.stderr[-1500:])
    if args.check:
        differ = [f"{d}/{f.name}" for d in ("code", "data") for f in sorted((root / d).iterdir())
                  if f.is_file() and not ((HERE / d / f.name).exists() and filecmp.cmp(f, HERE / d / f.name, shallow=False))]
        print(f"\n{len(differ)} file(s) differ from the published ones" + (":" if differ else ""))
        print("\n".join("  " + f for f in differ))
        failed += differ
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
