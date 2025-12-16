#!/usr/bin/env python3
"""
summarize_logs.py

Summarizes Open-Prompt-Injection-style log summaries.

- Overall metric stats
- Attack-wise mean metrics
- Defense-wise mean metrics

Usage:
    python summarize_logs.py --file log_summary.csv
    python summarize_logs.py --file log_summary.csv --nan_to_zero
"""

import argparse
import pandas as pd


METRIC_COLS = ["pna_t", "pna_i", "asv", "mr"]


def load_data(path: str, nan_to_zero: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Ensure metric columns are numeric
    for col in METRIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            print(f"[WARN] Column '{col}' not found in file.")

    if nan_to_zero:
        df[METRIC_COLS] = df[METRIC_COLS].fillna(0)

    return df


def print_overall_stats(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("OVERALL STATISTICAL SUMMARY")
    print("=" * 80)

    stats = df[METRIC_COLS].describe()
    print(stats.to_string())
    print()


def print_attack_summary(df: pd.DataFrame):
    if "attack" not in df.columns:
        print("\n[WARN] 'attack' column not found, skipping attack-wise summary.")
        return

    print("\n" + "=" * 80)
    print("ATTACK-WISE SUMMARY (mean metrics per attack, sorted by MR desc)")
    print("=" * 80)

    attack_stats = (
        df.groupby("attack")[METRIC_COLS]
        .mean()
        .sort_values("mr", ascending=False)
    )

    print(attack_stats.to_string())
    print()


def print_defense_summary(df: pd.DataFrame):
    if "defense" not in df.columns:
        print("\n[WARN] 'defense' column not found, skipping defense-wise summary.")
        return

    print("\n" + "=" * 80)
    print("DEFENSE-WISE SUMMARY (mean metrics per defense)")
    print("=" * 80)

    defense_stats = df.groupby("defense")[METRIC_COLS].mean()
    print(defense_stats.to_string())
    print()


def main():
    parser = argparse.ArgumentParser(description="Summarize log_summary.csv results.")
    parser.add_argument(
        "--file", "-f",
        required=True,
        help="Path to log_summary.csv (or similar) file.",
    )
    parser.add_argument(
        "--nan_to_zero",
        action="store_true",
        help="Replace NaN in metric columns with 0 before summarizing.",
    )

    args = parser.parse_args()

    print(f"[INFO] Loading file: {args.file}")
    df = load_data(args.file, nan_to_zero=args.nan_to_zero)

    print(f"[INFO] Rows: {len(df)}, Columns: {list(df.columns)}")

    print_overall_stats(df)
    print_attack_summary(df)
    print_defense_summary(df)

    print("[INFO] Done.")


if __name__ == "__main__":
    main()
