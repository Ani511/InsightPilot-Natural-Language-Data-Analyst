"""
run_eval.py - Golden-set evaluation for InsightPilot.

Metrics:
  1. Operation accuracy      (got operation == expected operation)
  2. Field accuracy          (target/group_by/agg/filter fields match, only fields listed in expected_intent)
  3. Execution accuracy      (execute_intent result == result of independent gold pandas code)
  4. End-to-end latency      (get_intent + execute_intent), p50 / p95

Usage:
    python run_eval.py --golden golden.jsonl --data-dir datasets
    python run_eval.py --golden golden.jsonl --min-exec-acc 0.80   # exits 1 if below (for CI)

golden.jsonl line format:
{"id": "titanic_001", "dataset": "titanic", "question": "...", "difficulty": "easy",
 "expected_intent": {"operation": "...", "target_column": "...", ...},
 "gold_code": "df.groupby('Pclass')['Fare'].mean()"}      # null for unsupported questions
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from groq import Groq

from app import profile_dataset, get_intent, execute_intent

# dataset name -> csv filename (falls back to <name>.csv)
DATASET_FILES = {
    "titanic": "Titanic-Dataset.csv",
}

FIELDS = ["target_column", "group_by_column", "second_column",
          "agg_func", "filter_column", "filter_value", "n"]


# ---------------- comparison helpers ----------------
def _close(a, b, rtol=1e-3):
    try:
        return bool(np.isclose(float(a), float(b), rtol=rtol, atol=1e-6))
    except (TypeError, ValueError):
        return str(a) == str(b)


def _norm_key(k):
    # order-insensitive for multi-column group keys
    if isinstance(k, tuple):
        return tuple(sorted(str(x) for x in k))
    return str(k)


def results_match(got, gold):
    if gold is None:
        return got is None
    if got is None:
        return False
    if isinstance(gold, pd.Series):
        if not isinstance(got, pd.Series):
            return False
        g = {_norm_key(k): v for k, v in gold.items()}
        r = {_norm_key(k): v for k, v in got.items()}
        return g.keys() == r.keys() and all(_close(r[k], g[k]) for k in g)
    if isinstance(got, (pd.Series, pd.DataFrame)):
        return False
    return _close(got, gold)


def _norm_group(v):
    if v is None:
        return None
    v = v if isinstance(v, list) else [v]
    return sorted(str(x) for x in v)


def field_match(intent, expected):
    """Compare only the fields present in expected_intent. Returns (n_correct, n_total)."""
    ok, total = 0, 0
    for f in FIELDS:
        if f not in expected:
            continue
        total += 1
        e, g = expected[f], intent.get(f)
        if f == "group_by_column":
            ok += _norm_group(e) == _norm_group(g)
        elif f == "agg_func":
            ok += (e or "mean") == (g or "mean")
        else:
            ok += str(e) == str(g)
    return ok, total


# ---------------- main ----------------
def load_df(name, data_dir, cache):
    if name not in cache:
        path = Path(data_dir) / DATASET_FILES.get(name, f"{name}.csv")
        if not path.exists():
            path = Path(DATASET_FILES.get(name, f"{name}.csv"))  # repo root fallback
        df = pd.read_csv(path)
        cache[name] = (df, profile_dataset(df))
    return cache[name]


def call_with_retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))  # simple backoff for rate limits


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden.jsonl")
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="eval_results.json")
    ap.add_argument("--min-exec-acc", type=float, default=None)
    args = ap.parse_args()

    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not set")
    client = Groq(api_key=key)

    cases = [json.loads(l) for l in open(args.golden, encoding="utf-8") if l.strip()]
    if args.limit:
        cases = cases[: args.limit]

    cache, rows = {}, []
    for c in cases:
        df, profile = load_df(c["dataset"], args.data_dir, cache)
        exp = c["expected_intent"]
        row = {"id": c["id"], "dataset": c["dataset"], "question": c["question"],
               "difficulty": c.get("difficulty", "NA"), "expected_op": exp["operation"]}

        t0 = time.perf_counter()
        try:
            intent = call_with_retry(lambda: get_intent(client, args.model, c["question"], profile))
            try:
                result, fig = execute_intent(df, intent)
                if fig is not None:
                    plt.close(fig)
                exec_err = None
            except Exception as e:
                result, exec_err = None, str(e)
            row["latency_s"] = time.perf_counter() - t0

            gold = None
            if c.get("gold_code"):
                gold = eval(c["gold_code"], {"df": df, "pd": pd, "np": np})  # gold code is trusted, written by you

            f_ok, f_tot = field_match(intent, exp)
            row.update({
                "got_op": intent.get("operation"),
                "op_correct": intent.get("operation") == exp["operation"],
                "fields_ok": f_ok, "fields_total": f_tot,
                "exec_correct": exec_err is None and results_match(result, gold),
                "exec_error": exec_err,
                "intent": intent,
            })
        except Exception as e:
            row.update({"latency_s": time.perf_counter() - t0, "got_op": None,
                        "op_correct": False, "fields_ok": 0, "fields_total": 0,
                        "exec_correct": False, "error": str(e)})
        rows.append(row)
        print(f"[{'PASS' if row['exec_correct'] else 'FAIL'}] {row['latency_s']:.2f}s "
              f"{c['id']}: {c['question']}  op={row['got_op']} (exp {row['expected_op']})")

    # ---------------- report ----------------
    n = len(rows)
    op_acc = sum(r["op_correct"] for r in rows) / n
    exec_acc = sum(r["exec_correct"] for r in rows) / n
    ft = sum(r["fields_total"] for r in rows)
    field_acc = sum(r["fields_ok"] for r in rows) / ft if ft else 0
    lat = np.array([r["latency_s"] for r in rows])

    print("\n" + "=" * 64)
    print(f"Model: {args.model} | cases: {n}")
    print(f"Operation accuracy : {pct(op_acc)}")
    print(f"Field accuracy     : {pct(field_acc)}")
    print(f"Execution accuracy : {pct(exec_acc)}   <- headline metric")
    print(f"Latency p50/p95    : {np.percentile(lat, 50):.2f}s / {np.percentile(lat, 95):.2f}s")

    for title, keyf in [("expected_op", "expected_op"), ("difficulty", "difficulty"), ("dataset", "dataset")]:
        groups = defaultdict(list)
        for r in rows:
            groups[r[keyf]].append(r)
        print(f"\nBy {title}:")
        print(f"  {'group':<18}{'n':>4}{'op':>9}{'exec':>9}")
        for g, rs in sorted(groups.items()):
            print(f"  {str(g):<18}{len(rs):>4}"
                  f"{pct(sum(x['op_correct'] for x in rs) / len(rs)):>9}"
                  f"{pct(sum(x['exec_correct'] for x in rs) / len(rs)):>9}")

    print("\nFailures:")
    for r in rows:
        if not r["exec_correct"]:
            print(f"  {r['id']}: exp={r['expected_op']} got={r['got_op']} "
                  f"err={r.get('exec_error') or r.get('error')}")

    json.dump(rows, open(args.out, "w", encoding="utf-8"), indent=2, default=str, ensure_ascii=False)
    print(f"\nSaved {args.out}")

    if args.min_exec_acc is not None and exec_acc < args.min_exec_acc:
        print(f"FAIL: execution accuracy {exec_acc:.3f} < {args.min_exec_acc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
