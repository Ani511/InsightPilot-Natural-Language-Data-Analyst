"""
validate_golden.py - runs every gold_code on the real CSVs (NO LLM, NO API key needed)
and flags typos / wrong columns / empty or suspicious gold answers.

    python validate_golden.py --golden golden.jsonl --data-dir datasets
    python validate_golden.py --golden golden.jsonl --show      # also print every gold answer to eyeball
"""
import argparse, json, sys, collections
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {"titanic": "Titanic-Dataset.csv"}
COLS = ["target_column", "second_column", "filter_column"]


def load(ds, data_dir):
    name = FILES.get(ds, f"{ds}.csv")
    for p in (Path(data_dir) / name, Path(name)):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(f"{name} not found in {data_dir}/ or current folder")


def short(x):
    if isinstance(x, pd.Series):
        return f"Series(len={len(x)}) " + x.head(3).round(3).to_dict().__repr__()
    return repr(round(x, 4) if isinstance(x, float) else x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden.jsonl")
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    cases = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    dfs, problems = {}, []
    ids = collections.Counter(c["id"] for c in cases)
    problems += [f"DUPLICATE id {i}" for i, n in ids.items() if n > 1]

    for c in cases:
        ds = c["dataset"]
        if ds not in dfs:
            dfs[ds] = load(ds, a.data_dir)
        df, exp = dfs[ds], c["expected_intent"]

        for k in COLS:
            v = exp.get(k)
            if v and v not in df.columns:
                problems.append(f"{c['id']}: {k}='{v}' is not a column of {ds}")
        g = exp.get("group_by_column")
        for col in (g if isinstance(g, list) else [g]) if g else []:
            if col not in df.columns:
                problems.append(f"{c['id']}: group_by '{col}' is not a column of {ds}")

        code = c.get("gold_code")
        if exp["operation"] == "unsupported":
            if code:
                problems.append(f"{c['id']}: unsupported case should have gold_code null")
            continue
        if not code:
            problems.append(f"{c['id']}: answerable case without gold_code")
            continue
        try:
            res = eval(code, {"df": df, "pd": pd, "np": np})
        except Exception as e:
            problems.append(f"{c['id']}: gold_code CRASHED -> {type(e).__name__}: {e}")
            continue
        if res is None or (isinstance(res, float) and np.isnan(res)):
            problems.append(f"{c['id']}: gold is None/NaN")
        elif isinstance(res, pd.Series) and len(res) == 0:
            problems.append(f"{c['id']}: gold is an EMPTY series")
        elif isinstance(res, (int, float, np.integer, np.floating)) and res == 0:
            problems.append(f"{c['id']}: gold is 0 (check the filter value/spelling)")
        if a.show:
            print(f"{c['id']:<14}{c['question'][:58]:<60}{short(res)}")

    print(f"\nCases: {len(cases)}")
    for key in ("dataset", "difficulty"):
        print(key, dict(collections.Counter(c[key] for c in cases)))
    print("operation", dict(collections.Counter(c["expected_intent"]["operation"] for c in cases)))
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll gold_code ran cleanly.")


if __name__ == "__main__":
    main()
