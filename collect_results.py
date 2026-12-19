#!/usr/bin/env python3
"""Collect all result files into one small tarball for sending back.

Usage: python3 collect_results.py [--results-dir results]
Output: results/desktop_results_bundle.tar.gz
"""
import argparse
import os
import tarfile
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()
    rd = os.path.abspath(args.results_dir)
    out = os.path.join(rd, "desktop_results_bundle.tar.gz")
    exts = (".json", ".md", ".png", ".svg", ".csv", ".log", ".jsonl.gz")
    files = []
    for dirpath, dirs, names in os.walk(rd):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".ipynb_checkpoints")]
        for n in names:
            p = os.path.join(dirpath, n)
            if os.path.abspath(p) == out:
                continue
            if n.endswith(exts):
                files.append(p)
    files.sort()
    with tarfile.open(out, "w:gz") as tf:
        for p in files:
            tf.add(p, arcname=os.path.relpath(p, rd))
    size = os.path.getsize(out)
    print(f"collected {len(files)} files -> {out} ({size / 1024:.1f} KiB)")
    for p in files:
        print(" ", os.path.relpath(p, rd))


if __name__ == "__main__":
    main()
