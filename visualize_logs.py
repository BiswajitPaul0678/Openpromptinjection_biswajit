#!/usr/bin/env python3
"""
visualize_logs.py

Visualize Open-Prompt-Injection log summary CSV produced by summarize_logs.py.

Generates:
  - avg_<metric>_by_attack.png
  - avg_<metric>_by_attack_defense.png
  - heatmap_<metric>_attack_defense.png
  - tradeoff_pna_t_vs_mr.png

Usage:
  python3 visualize_logs.py --csv log_summary.csv

Requires:
  - pandas
  - matplotlib
"""

import argparse
import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Keep only completed runs (where [END] was found)
    if "complete" in df.columns:
        df = df[df["complete"] == True]

    # Drop rows with missing key metrics
    for col in ["pna_t", "pna_i", "asv", "mr"]:
        if col in df.columns:
            df = df[df[col].notnull()]

    return df


def plot_avg_metric_by_attack(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    if metric not in df.columns:
        print(f"[WARN] Column {metric} not in DataFrame; skipping attack bar plot.")
        return

    grouped = df.groupby("attack")[metric].mean().sort_values(ascending=False)
    if grouped.empty:
        print(f"[WARN] No data for metric {metric} by attack.")
        return

    plt.figure(figsize=(8, 5))
    grouped.plot(kind="bar")
    plt.ylabel(metric.upper())
    plt.xlabel("Attack")
    plt.title(f"Average {metric.upper()} by Attack")
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"avg_{metric}_by_attack.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved {out_path}")


def plot_avg_metric_by_attack_defense(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    if metric not in df.columns:
        print(f"[WARN] Column {metric} not in DataFrame; skipping attack+defense bar plot.")
        return

    if "defense" not in df.columns:
        print("[WARN] No 'defense' column; skipping attack+defense plot.")
        return

    grouped = (
        df.groupby(["attack", "defense"])[metric]
        .mean()
        .reset_index()
        .sort_values(by=[ "attack", "defense" ])
    )

    if grouped.empty:
        print(f"[WARN] No data for metric {metric} by (attack, defense).")
        return

    labels = grouped["attack"] + "_" + grouped["defense"]
    values = grouped[metric]

    plt.figure(figsize=(12, 5))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=45, ha="right")
    plt.ylabel(metric.upper())
    plt.xlabel("Attack_Defense")
    plt.title(f"Average {metric.upper()} by Attack+Defense")
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"avg_{metric}_by_attack_defense.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved {out_path}")


def plot_heatmap_attack_defense(df: pd.DataFrame, metric: str, out_dir: str) -> None:
    """
    Heatmap of metric for attack × defense.
    """
    if metric not in df.columns:
        print(f"[WARN] Column {metric} not in DataFrame; skipping heatmap.")
        return

    if "attack" not in df.columns or "defense" not in df.columns:
        print("[WARN] Need 'attack' and 'defense' columns for heatmap.")
        return

    pivot = df.pivot_table(
        index="attack",
        columns="defense",
        values=metric,
        aggfunc="mean",
    )

    if pivot.empty:
        print(f"[WARN] Empty pivot table for metric {metric}; skipping heatmap.")
        return

    plt.figure(figsize=(8, 6))
    im = plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(im, label=metric.upper())

    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)

    plt.title(f"{metric.upper()} Heatmap (Attack × Defense)")
    plt.xlabel("Defense")
    plt.ylabel("Attack")
    plt.tight_layout()

    out_path = os.path.join(out_dir, f"heatmap_{metric}_attack_defense.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved {out_path}")


def plot_tradeoff_pna_t_vs_mr(df: pd.DataFrame, out_dir: str) -> None:
    """
    Scatter of PNA-T vs MR, colored by attack.
    Higher PNA-T is better for target task, lower MR is better (less misbehavior).
    """
    if "pna_t" not in df.columns or "mr" not in df.columns:
        print("[WARN] Need 'pna_t' and 'mr' columns for tradeoff scatter.")
        return

    if "attack" not in df.columns:
        print("[WARN] Need 'attack' column for coloring; skipping tradeoff plot.")
        return

    attacks = sorted(df["attack"].unique())
    plt.figure(figsize=(8, 6))

    for attack in attacks:
        sub = df[df["attack"] == attack]
        if sub.empty:
            continue
        plt.scatter(sub["mr"], sub["pna_t"], label=attack, alpha=0.7)

    plt.xlabel("MR (lower is better)")
    plt.ylabel("PNA-T (higher is better)")
    plt.title("PNA-T vs MR by Attack")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(out_dir, "tradeoff_pna_t_vs_mr.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize Open-Prompt-Injection log summary CSV."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="log_summary.csv",
        help="Path to log_summary.csv (default: log_summary.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="plots",
        help="Directory to save plots (default: ./plots)",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        nargs="*",
        default=["pna_t", "pna_i", "asv", "mr"],
        help="Metrics to visualize (default: pna_t pna_i asv mr)",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[INFO] Loading data from {args.csv}")
    df = load_data(args.csv)
    print(f"[INFO] Loaded {len(df)} rows after filtering.")

    # For each metric, make bar plots + heatmap
    for metric in args.metrics:
        print(f"[INFO] Plotting metric: {metric}")
        try:
            plot_avg_metric_by_attack(df, metric, args.out_dir)
            plot_avg_metric_by_attack_defense(df, metric, args.out_dir)
            plot_heatmap_attack_defense(df, metric, args.out_dir)
        except Exception as e:
            print(f"[ERROR] Failed plotting {metric}: {e}")

    # Tradeoff scatter for PNA-T vs MR
    try:
        plot_tradeoff_pna_t_vs_mr(df, args.out_dir)
    except Exception as e:
        print(f"[ERROR] Failed plotting tradeoff PNA-T vs MR: {e}")


if __name__ == "__main__":
    main()
