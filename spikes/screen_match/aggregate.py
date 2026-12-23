"""Summarise bench.py JSONL results as Markdown tables.

usage: python aggregate.py RESULTS.jsonl [accuracy|ablation|lag|timing]
"""
import json
import sys
from collections import defaultdict

import numpy as np

CORRECT_DEG = 1.0
WRONG_DEG = 2.0


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(x):
    return f"{100 * x:.0f}%"


def med(values, fmt="{:.2f}"):
    values = [v for v in values if v is not None]
    return fmt.format(float(np.median(values))) if values else "-"


def p90(values, fmt="{:.2f}"):
    values = [v for v in values if v is not None]
    return fmt.format(float(np.percentile(values, 90))) if values else "-"


def outcome(r):
    if not r["accepted"] or r.get("grid_deg_mean") is None:
        return "none"
    if r["grid_deg_mean"] <= CORRECT_DEG:
        return "correct"
    if r["grid_deg_mean"] > WRONG_DEG:
        return "wrong"
    return "imprecise"


def summary_rows(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return groups


def accuracy(rows, min_in_frame=0.5):
    rows = [r for r in rows if r["in_frame"] >= min_in_frame]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    print(f"### All scenarios, screen >= {int(min_in_frame * 100)}% in frame (n per method = {sum(1 for r in rows if r['method'] == methods[0])})\n")
    print("| method | found & correct (<=1°) | wrong place (>2°) | imprecise (1-2°) | no fix | median err px | median err ° | p90 err ° (correct) | median corner ° | median ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        oc = [outcome(r) for r in rs]
        good = [r for r, o in zip(rs, oc) if o == "correct"]
        ms = [1000 * (r.get("t_template", 0) + r.get("t_locate", 0) + r.get("t_ecc", 0)) for r in rs]
        print(f"| {m} | {pct(oc.count('correct') / len(rs))} | {pct(oc.count('wrong') / len(rs))} | {pct(oc.count('imprecise') / len(rs))} | {pct(oc.count('none') / len(rs))} | "
              f"{med([r['grid_px_mean'] for r in good], '{:.1f}')} | {med([r['grid_deg_mean'] for r in good])} | {p90([r['grid_deg_mean'] for r in good])} | "
              f"{med([r['corner_deg_max'] for r in good])} | {med(ms, '{:.0f}')} |")
    scen = list(dict.fromkeys(r["scenario"] + ("" if r["scenario"].startswith("dual") is False else f"/m{r['monitor']}") for r in rows))
    print(f"\n### Correct (<=1°) / wrong place (>2°) by scenario\n")
    print("| method | " + " | ".join(scen) + " |")
    print("|---|" + "---|" * len(scen))
    for m in methods:
        cells = []
        for s in scen:
            rs = [r for r in rows if r["method"] == m and (r["scenario"] + ("" if not r["scenario"].startswith("dual") else f"/m{r['monitor']}")) == s]
            oc = [outcome(r) for r in rs]
            cells.append(f"{pct(oc.count('correct') / len(rs))} / {pct(oc.count('wrong') / len(rs))} (n={len(rs)})" if rs else "-")
        print(f"| {m} | " + " | ".join(cells) + " |")


def ablation(rows):
    rows = [r for r in rows if r["in_frame"] >= 0.5]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    abls = list(dict.fromkeys(r["ablation"] for r in rows))
    for m in methods:
        print(f"\n### {m}: correct (<=1°) by degradation removed\n")
        scen = list(dict.fromkeys(r["scenario"] for r in rows))
        print("| condition | " + " | ".join(scen) + " |")
        print("|---|" + "---|" * len(scen))
        for a in abls:
            cells = []
            for s in scen:
                rs = [r for r in rows if r["method"] == m and r["ablation"] == a and r["scenario"] == s]
                oc = [outcome(r) for r in rs]
                cells.append(f"{pct(oc.count('correct') / len(rs))}" if rs else "-")
            print(f"| {a} | " + " | ".join(cells) + " |")


def lag(rows):
    print("| content | speed px/s | method | static mask | lag 0 | lag 30 ms | lag 50 ms | lag 100 ms |")
    print("|---|---|---|---|---|---|---|---|")
    keys = list(dict.fromkeys((r["scenario"], r["speed"], r["method"], r["static_mask"]) for r in rows))
    for k in keys:
        cells = []
        for lag_ms in (0, 30, 50, 100):
            rs = [r for r in rows if (r["scenario"], r["speed"], r["method"], r["static_mask"]) == k and r["lag_ms"] == lag_ms]
            oc = [outcome(r) for r in rs]
            errs = [r["grid_px_mean"] for r in rs if r["accepted"] and r.get("grid_px_mean") is not None]
            cells.append(f"{pct(oc.count('correct') / len(rs))} ok, med {med(errs, '{:.0f}')} px")
        print(f"| {k[0]} | {k[1]} | {k[2]} | {'yes' if k[3] else 'no'} | " + " | ".join(cells) + " |")


def propagate(rows):
    rows = [r for r in rows if r["in_frame"] >= 0.5]
    print("| content | method | gap ms | n | tracked & <=1° | wrong place >2° | no fix | median err ° | p90 err ° |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in dict.fromkeys(r["scenario"] + f"/m{r['monitor']}" for r in rows):
        for method in dict.fromkeys(r["method"] for r in rows):
            for g in (33, 100, 333):
                rs = [r for r in rows if r["scenario"] + f"/m{r['monitor']}" == s and r["gap_ms"] == g and r["method"] == method]
                if not rs:
                    continue
                oc = [outcome(r) for r in rs]
                errs = [r["grid_deg_mean"] for r in rs if r["accepted"]]
                print(f"| {s} | {method} | {g} | {len(rs)} | {pct(oc.count('correct') / len(rs))} | {pct(oc.count('wrong') / len(rs))} | "
                      f"{pct(oc.count('none') / len(rs))} | {med(errs)} | {p90(errs)} |")


def timing(rows):
    print("| method | template ms (median) | frame+match+RANSAC ms (median) | ECC ms (median) | total median | total p90 |")
    print("|---|---|---|---|---|---|")
    for m in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == m]
        tot = [1000 * (r["t_template"] + r["t_locate"] + r["t_ecc"]) for r in rs]
        print(f"| {m} | {med([1000 * r['t_template'] for r in rs], '{:.0f}')} | {med([1000 * r['t_locate'] for r in rs], '{:.0f}')} | "
              f"{med([1000 * r['t_ecc'] for r in rs], '{:.0f}')} | {med(tot, '{:.0f}')} | {p90(tot, '{:.0f}')} |")


if __name__ == "__main__":
    rows = load(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "accuracy"
    if mode == "accuracy":
        accuracy(rows)
        print()
        accuracy(rows, 0.0)
    else:
        globals()[mode](rows)
