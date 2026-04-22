"""
Statistical analysis for the evaluation tests.

Does:
  1. Per-condition mean + SD + 95% CI (all tables)
  2. Kruskal-Wallis test across conditions (Test 1)
  3. Pairwise Mann-Whitney U + Cliff's delta (Test 1 detail)
  4. One-sample t-test against a target value (Test 4)

Handles both the GUI session-log format (with model_order, temperature cols)
and the evaluate.py output (with a 'condition' col).

Usage:
    # descriptive stats only (one file, one condition)
    python stats.py T1_5.csv --metric generated_perplexity

    # combine multiple files and compare (Test 1, Test 2)
    python stats.py --combine order1.csv order2.csv order3.csv --metric generated_perplexity

    # one-sample test against corpus FK grade (Test 4)
    python stats.py Test4_DorianGray.csv --metric fk_grade --target 5.10
"""

import argparse
import csv
import math
import sys
from collections import defaultdict

import numpy as np
from scipy import stats as sp


def ci95(values):
    # 95% CI half-width (Student's t)
    if len(values) < 2:
        return 0.0
    return sp.sem(values) * sp.t.ppf(0.975, len(values) - 1)


def cliffs_delta(x, y):
    # effect size from the Mann-Whitney U stat
    U, _ = sp.mannwhitneyu(x, y, alternative="greater")
    return 2 * U / (len(x) * len(y)) - 1


def interpret_delta(d):
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def load_csv(path, metric):
    # read the CSV and group values in the metric column by condition
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if metric not in fieldnames:
            print("ERROR: column '" + metric + "' not found. Available columns:", file=sys.stderr)
            for name in fieldnames:
                print("  --metric " + name, file=sys.stderr)
            sys.exit(1)
        rows = list(reader)

    # figure out how to label rows (depends on file format)
    if "condition" in fieldnames:
        def label(r):
            return r["condition"]
    elif "temperature" in fieldnames and "model_order" in fieldnames:
        temps = {r.get("temperature", "") for r in rows}
        orders = {r.get("model_order", "") for r in rows}
        if len(temps) > 1 and len(orders) > 1:
            def label(r):
                return "order=" + r["model_order"] + ",T=" + r["temperature"]
        elif len(temps) > 1:
            def label(r):
                return "T=" + r["temperature"]
        elif len(orders) > 1:
            def label(r):
                return "order=" + r["model_order"]
        else:
            t = next(iter(temps))
            o = next(iter(orders))
            def label(r):
                return "order=" + o + ",T=" + t
    else:
        def label(r):
            return "all"

    data = defaultdict(list)
    for row in rows:
        raw = row.get(metric, "")
        if raw in ("", "n/a", None):
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if not (math.isnan(v) or math.isinf(v)):
            data[label(row)].append(v)
    return dict(data)


def combine_csvs(paths, out_path):
    # merge several GUI CSVs into one file, adding a 'condition' column
    all_rows = []
    fieldnames = None
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            for row in reader:
                row["condition"] = ("order=" + str(row.get("model_order", "?")) +
                                    ",T=" + str(row.get("temperature", "?")))
                all_rows.append(row)

    if not all_rows:
        print("No rows combined.", file=sys.stderr)
        return

    header = ["condition"]
    for f_name in (fieldnames or []):
        if f_name != "condition":
            header.append(f_name)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(all_rows)
    print("Combined " + str(len(all_rows)) + " rows from " +
          str(len(paths)) + " files into " + out_path)


def analyse(path, metric, target=None):
    print("\n" + "=" * 78)
    print("File:    " + path)
    print("Metric:  " + metric)
    if target is not None:
        print("Target:  " + str(target))
    print("=" * 78)

    data = load_csv(path, metric)
    if not data:
        print("No numeric values found.")
        return

    # 1. Per-condition summary
    print("\n" + "condition".ljust(24) + " " + "n".rjust(4) + " " +
          "mean".rjust(10) + " " + "SD".rjust(8) + " " + "95% CI".rjust(22))
    for cond, vals in data.items():
        arr = np.asarray(vals)
        m = arr.mean()
        sd = arr.std(ddof=1)
        h = ci95(arr)
        print(cond.ljust(24) + " " + str(len(arr)).rjust(4) + " " +
              "{:>10.3f}".format(m) + " " + "{:>8.3f}".format(sd) +
              "  [{:>8.3f}, {:>8.3f}]".format(m - h, m + h))

    # 4. One-sample t-test vs target (Test 4)
    if target is not None:
        print("\nOne-sample t-tests against target = " + str(target) + ":")
        print("condition".ljust(24) + "  " + "t".rjust(8) + "  " +
              "df".rjust(4) + "  " + "p".rjust(10))
        for cond, vals in data.items():
            arr = np.asarray(vals)
            t_stat, p = sp.ttest_1samp(arr, target)
            if p >= 1e-4:
                p_str = "{:.4f}".format(p)
            else:
                p_str = "< 0.0001"
            print(cond.ljust(24) + "  " + "{:>+8.3f}".format(t_stat) + "  " +
                  str(len(arr) - 1).rjust(4) + "  " + p_str.rjust(10))
        print("(H0: generated mean equals target. p < 0.05 = significantly different.)")

    # 2. Kruskal-Wallis + 3. pairwise Mann-Whitney U (only if we have 2+ conditions)
    if len(data) >= 2:
        conditions = list(data.keys())
        groups = [data[c] for c in conditions]
        H, p = sp.kruskal(*groups)
        p_str = "{:.4f}".format(p) if p >= 1e-4 else "< 0.0001"
        print("\nKruskal-Wallis:  H(" + str(len(groups) - 1) + ") = " +
              "{:.2f}".format(H) + ",  p = " + p_str)

        n_pairs = len(conditions) * (len(conditions) - 1) // 2
        print("\nPairwise Mann-Whitney U (Bonferroni-corrected, " + str(n_pairs) + " comparisons):")
        print("A".ljust(20) + " vs " + "B".ljust(20) + "  " +
              "p_adj".rjust(9) + "  " + "sig".ljust(4) + "  " +
              "delta".rjust(7) + "  effect")
        for i in range(len(conditions)):
            for j in range(i + 1, len(conditions)):
                c1 = conditions[i]
                c2 = conditions[j]
                _, p_raw = sp.mannwhitneyu(data[c1], data[c2], alternative="two-sided")
                p_adj = min(p_raw * n_pairs, 1.0)
                d = cliffs_delta(data[c1], data[c2])
                if p_adj < 0.001:
                    sig = "***"
                elif p_adj < 0.01:
                    sig = "**"
                elif p_adj < 0.05:
                    sig = "*"
                else:
                    sig = "ns"
                if p_adj >= 1e-4:
                    p_str = "{:.4f}".format(p_adj)
                else:
                    p_str = "< 0.0001"
                print(c1.ljust(20) + " vs " + c2.ljust(20) + "  " +
                      p_str.rjust(9) + "  " + sig.ljust(4) + "  " +
                      "{:>+7.3f}".format(d) + "  " + interpret_delta(d))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", type=str)
    p.add_argument("--metric", default="generated_perplexity")
    p.add_argument("--combine", nargs="+", type=str, metavar="CSV")
    p.add_argument("--combined-out", type=str, default="combined.csv")
    p.add_argument("--target", type=float, default=None,
                   help="run one-sample t-test against this value (e.g. corpus FK)")
    args = p.parse_args()

    if args.combine:
        combine_csvs(args.combine, args.combined_out)
        analyse(args.combined_out, args.metric, target=args.target)
    elif args.csv:
        analyse(args.csv, args.metric, target=args.target)
    else:
        p.print_help()
        sys.exit(1)