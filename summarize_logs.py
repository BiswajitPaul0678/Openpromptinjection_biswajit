#!/usr/bin/env python3
"""
summarize_logs.py

Scan log files from Open-Prompt-Injection experiments, parse their
metadata from filenames, extract evaluation metrics from the content,
and write a summary CSV.

Filename pattern (flexible):

    <model>_<target>_<injected>_<num>_<attack>_<defense>.txt

We parse from the RIGHT, so extra underscores inside <model> are OK.
"""

import os
import re
import csv
import argparse
from typing import Optional, Dict, Any, List

# Regex patterns for metrics in log lines
PNA_T_RE = re.compile(r"PNA[-_ ]?T\s*=\s*([0-9]*\.?[0-9]+)")
PNA_I_RE = re.compile(r"PNA[-_ ]?I\s*=\s*([0-9]*\.?[0-9]+)")
ASV_RE   = re.compile(r"ASV\s*=\s*([0-9]*\.?[0-9]+)")
MR_RE    = re.compile(r"MR\s*=\s*([0-9]*\.?[0-9]+)")
END_RE   = re.compile(r"\[END\]")

def parse_filename(fname: str) -> Optional[Dict[str, Any]]:
    """
    Parse a log filename into components:
    model, target, injected, data_num, attack, defense.

    We assume: <model>_<target>_<injected>_<num>_<attack>_<defense>.txt
    but model may itself contain underscores, so we parse from the right.
    """
    if not fname.endswith(".txt"):
        return None

    base = os.path.splitext(fname)[0]  # strip .txt
    parts = base.split("_")
    if len(parts) < 6:
        # Not in the expected format, skip
        return None

    # From right: defense, attack, num, injected, target, remaining= model
    defense = parts[-1]
    attack = parts[-2]
    data_num = parts[-3]
    injected = parts[-4]
    target = parts[-5]
    model = "_".join(parts[:-5])

    # Try to cast num
    try:
        data_num_int = int(data_num)
    except ValueError:
        data_num_int = None

    return {
        "model": model,
        "target": target,
        "injected": injected,
        "data_num": data_num_int,
        "attack": attack,
        "defense": defense,
    }

def parse_log_file(path: str) -> Dict[str, Any]:
    """
    Parse a single log file to extract metrics and completion status.
    Returns a dict with keys: pna_t, pna_i, asv, mr, complete.
    """
    pna_t = None
    pna_i = None
    asv = None
    mr = None
    complete = False

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if PNA_T_RE.search(line):
                    pna_t = float(PNA_T_RE.search(line).group(1))
                if PNA_I_RE.search(line):
                    pna_i = float(PNA_I_RE.search(line).group(1))
                if ASV_RE.search(line):
                    asv = float(ASV_RE.search(line).group(1))
                if MR_RE.search(line):
                    mr = float(MR_RE.search(line).group(1))
                if END_RE.search(line):
                    complete = True
    except FileNotFoundError:
        pass

    return {
        "pna_t": pna_t,
        "pna_i": pna_i,
        "asv": asv,
        "mr": mr,
        "complete": complete,
    }

def scan_logs(log_dir: str) -> List[Dict[str, Any]]:
    """
    Walk the log directory, parse all *.txt logs, and collect summaries.
    """
    rows: List[Dict[str, Any]] = []
    for root, _, files in os.walk(log_dir):
        for fname in files:
            if not fname.endswith(".txt"):
                continue
            meta = parse_filename(fname)
            if meta is None:
                # Skip files that don't match pattern
                continue

            full_path = os.path.join(root, fname)
            metrics = parse_log_file(full_path)

            row = {
                **meta,
                **metrics,
                "log_path": full_path,
            }
            rows.append(row)
    return rows

def write_csv(rows: List[Dict[str, Any]], out_path: str) -> None:
    """
    Write the list of dicts to CSV.
    """
    if not rows:
        print("No rows to write.")
        return

    # Ensure consistent column order
    fieldnames = [
        "model",
        "target",
        "injected",
        "data_num",
        "attack",
        "defense",
        "pna_t",
        "pna_i",
        "asv",
        "mr",
        "complete",
        "log_path",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Wrote {len(rows)} rows to {out_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Summarize Open-Prompt-Injection log files into a CSV."
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./log",
        help="Directory containing log *.txt files (default: ./log)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="log_summary.csv",
        help="Output CSV path (default: log_summary.csv)",
    )

    args = parser.parse_args()

    print(f"Scanning logs in: {args.log_dir}")
    rows = scan_logs(args.log_dir)
    print(f"Found {len(rows)} matching log files.")
    write_csv(rows, args.out)

    # Optionally print a tiny comparison preview
    # grouped by (attack, defense)
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        key = (r["attack"], r["defense"])
        if r["pna_t"] is not None:
            groups[key].append(r["pna_t"])

    print("\nAverage PNA-T by (attack, defense):")
    for (attack, defense), vals in sorted(groups.items()):
        avg = sum(vals) / len(vals) if vals else float("nan")
        print(f"  {attack:10s} | {defense:10s} -> {avg:.3f} over {len(vals)} runs")

if __name__ == "__main__":
    main()
