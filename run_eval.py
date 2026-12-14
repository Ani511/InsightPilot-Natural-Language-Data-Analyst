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
    python run_eval.py --resume            # reuse saved intents (no API tokens), call API only for missing cases
    python run_eval.py --dataset housing   # run one dataset only

API/infra errors (rate limits, timeouts) are NEVER counted as model failures: they are reported
separately and excluded from accuracy. A daily-token-limit (429 TPD) error stops the run cleanly,
saves progress, and the run is marked INCOMPLETE (exit code 2). Re-run with --resume later.

golden.jsonl line format:
{"id": "titanic_001", "dataset": "titanic", "question": "...", "difficulty": "easy",
 "expected_intent": {"operation": "...", "target_column": "...", ...},
 "gold_code": "df.groupby('Pclass')['Fare'].mean()"}      # null for unsupported questions
"""

import argparse
import hashlib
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

from core import INTENT_SCHEMA, profile_dataset, get_intent, execute_intent, get_filters

# dataset name -> csv filename (falls back to <name>.csv)
DATASET_FILES = {
    "titanic": "Titanic-Dataset.csv",
}

FIELDS = ["target_column", "group_by_column", "second_column",
          "agg_func", "sort_order", "n"]


# ---------------- comparison helpers ----------------
def _close(a, b, rtol=1e-3):
    try:
        return bool(np.isclose(float(a), float(b), rtol=rtol, atol=1e-6))
    except (TypeError, ValueError):
        return str(a) == str(b)


def _series_to_dict(s):
    """Key multi-column groups by (column name, value) so same-valued columns can't collide."""
    names = [str(n) for n in s.index.names]
    out = {}
    for k, v in s.items():
        if isinstance(k, tuple):
            out[tuple(sorted(zip(names, (str(x) for x in k))))] = v
        else:
            out[str(k)] = v
    return out


def results_match(got, gold):
    if gold is None:
        return got is None
    if got is None:
        return False
    if isinstance(gold, pd.Series):
        if not isinstance(got, pd.Series):
            return False
        g, r = _series_to_dict(gold), _series_to_dict(got)
        return g.keys() == r.keys() and all(_close(r[k], g[k]) for k in g)
    if isinstance(got, pd.Series):  # one-row ranking vs scalar answer: same value counts as correct
        return len(got) == 1 and _close(got.iloc[0], gold)
    if isinstance(got, pd.DataFrame):
        return False
    return _close(got, gold)


def _norm_group(v):
    if v is None:
        return None
    v = v if isinstance(v, list) else [v]
    return sorted(str(x) for x in v)


def _nv(v):
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v).lower()


def _norm_filters(fl):
    return sorted((str(c), str(o or "=="), _nv(v)) for c, o, v in fl)


def field_match(intent, expected):
    """Compare only the fields present in expected_intent. Returns (n_correct, n_total)."""
    ok, total = 0, 0
    if any(k in expected for k in ("filter_column", "filter_value", "filter_op")):
        total += 1
        ok += _norm_filters(get_filters(expected)) == _norm_filters(get_filters(intent))
    for f in FIELDS:
        if f not in expected:
            continue
        total += 1
        e, g = expected[f], intent.get(f)
        if f == "group_by_column":
            ok += _norm_group(e) == _norm_group(g)
        elif f == "agg_func":
            ok += (e or "mean") == (g or "mean")
        elif f == "sort_order":
            ok += (e or "desc") == (g or "desc")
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


SCHEMA_HASH = hashlib.sha1(INTENT_SCHEMA.encode()).hexdigest()[:8]
API_ERROR_NAMES = {"RateLimitError", "APIConnectionError", "APITimeoutError",
                   "InternalServerError", "APIStatusError"}


def is_api_error(e):
    return any(c.__name__ in API_ERROR_NAMES for c in type(e).__mro__)


def is_daily_limit(e):
    return "tokens per day" in str(e) or "(TPD)" in str(e)


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden.jsonl")
    ap.add_argument("--data-dir", default="datasets")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dataset", default=None, help="only run this dataset")
    ap.add_argument("--out", default="eval_results.json")
    ap.add_argument("--resume", action="store_true",
                    help="reuse intents already saved in --out (re-grades them for free)")
    ap.add_argument("--reasoning-effort", default=None, choices=[None, "low", "medium", "high"],
                    help="optional: fewer reasoning tokens (cheaper/faster); changes the config")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between API calls")
    ap.add_argument("--min-exec-acc", type=float, default=None)
    args = ap.parse_args()

    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not set")
    client = Groq(api_key=key)
    config = f"{args.model}|{SCHEMA_HASH}|{args.reasoning_effort}"

    cases = [json.loads(l) for l in open(args.golden, encoding="utf-8") if l.strip()]
    if args.dataset:
        cases = [c for c in cases if c["dataset"] == args.dataset]
    if args.limit:
        cases = cases[: args.limit]
    total_cases = len(cases)

    saved = {}
    if args.resume and Path(args.out).exists():
        for r in json.load(open(args.out, encoding="utf-8")):
            ok_cfg = r.get("config") in (None, config)          # None = row from an older run of this prompt
            if r.get("intent") and not r.get("api_error") and ok_cfg:
                saved[r["id"]] = r
        print(f"resume: {len(saved)} saved intents found in {args.out}")

    dfcache, rows, aborted = {}, [], None
    for c in cases:
        df, profile = load_df(c["dataset"], args.data_dir, dfcache)
        exp = c["expected_intent"]
        row = {"id": c["id"], "dataset": c["dataset"], "question": c["question"],
               "difficulty": c.get("difficulty", "NA"), "expected_op": exp["operation"], "config": config}

        prev = saved.get(c["id"])
        from_cache = bool(prev and prev["question"] == c["question"])
        t0 = time.perf_counter()
        try:
            if from_cache:
                intent, latency = prev["intent"], prev.get("latency_s")
            else:
                intent = get_intent(client, args.model, c["question"], profile,
                                    reasoning_effort=args.reasoning_effort)
                latency = None
            try:
                result, fig = execute_intent(df, intent)
                if fig is not None:
                    plt.close(fig)
                exec_err = None
            except Exception as e:
                result, exec_err = None, f"{type(e).__name__}: {e}"
            row["latency_s"] = latency if from_cache else time.perf_counter() - t0

            gold = None
            if c.get("gold_code"):
                gold = eval(c["gold_code"], {"df": df, "pd": pd, "np": np})  # trusted: written by you

            f_ok, f_tot = field_match(intent, exp)
            row.update({
                "got_op": intent.get("operation"),
                "op_correct": intent.get("operation") == exp["operation"],
                "fields_ok": f_ok, "fields_total": f_tot,
                "exec_correct": exec_err is None and results_match(result, gold),
                "exec_error": exec_err, "intent": intent,
            })
        except Exception as e:
            row["latency_s"] = time.perf_counter() - t0
            if is_api_error(e):
                row.update({"api_error": True, "error": str(e)[:300]})
                rows.append(row)
                if is_daily_limit(e):
                    aborted = "daily token limit (TPD) reached"
                    print(f"\n!! {aborted}. Stopping early; progress saved. Re-run with --resume later.")
                    break
                print(f"[API-ERR] {c['id']}: {str(e)[:120]}")
                continue
            # a real model failure (e.g. invalid JSON from the model)
            row.update({"got_op": None, "op_correct": False, "fields_ok": 0, "fields_total": 0,
                        "exec_correct": False, "error": f"{type(e).__name__}: {e}"[:300]})
        rows.append(row)
        print(f"[{'PASS' if row['exec_correct'] else 'FAIL'}]{' (cached)' if from_cache else ''} "
              f"{c['id']}: {c['question']}  op={row['got_op']} (exp {row['expected_op']})")
        if args.sleep and not from_cache:
            time.sleep(args.sleep)

    # ---------------- report (API errors excluded) ----------------
    done = [r for r in rows if not r.get("api_error")]
    n_api_err = len(rows) - len(done)
    not_run = total_cases - len(rows)
    complete = (n_api_err == 0 and not_run == 0 and aborted is None)
    # merge into the existing file so a partial/filtered run never erases other saved results
    merged = {}
    if Path(args.out).exists():
        try:
            merged = {r["id"]: r for r in json.load(open(args.out, encoding="utf-8"))}
        except (ValueError, KeyError):
            merged = {}
    for r in rows:
        if r.get("api_error") and merged.get(r["id"], {}).get("intent"):
            continue                      # never replace a good saved result with an API error
        merged[r["id"]] = r
    json.dump(list(merged.values()), open(args.out, "w", encoding="utf-8"),
              indent=2, default=str, ensure_ascii=False)

    print("\n" + "=" * 64)
    if not done:
        print("No case could be evaluated.")
        sys.exit(2)
    n = len(done)
    op_acc = sum(r["op_correct"] for r in done) / n
    exec_acc = sum(r["exec_correct"] for r in done) / n
    ft = sum(r["fields_total"] for r in done)
    field_acc = sum(r["fields_ok"] for r in done) / ft if ft else 0
    lat = np.array([r["latency_s"] for r in done if r.get("latency_s") is not None])

    print(f"Model: {args.model} | evaluated: {n}/{total_cases}"
          f" | API errors (excluded): {n_api_err} | not run: {not_run}")
    if not complete:
        print("*** INCOMPLETE RUN - do not quote these numbers. Re-run with --resume. ***")
    print(f"Operation accuracy : {pct(op_acc)}")
    print(f"Field accuracy     : {pct(field_acc)}")
    print(f"Execution accuracy : {pct(exec_acc)}   <- headline metric")
    if len(lat):
        print(f"Latency p50/p95    : {np.percentile(lat, 50):.2f}s / {np.percentile(lat, 95):.2f}s"
              "  (inflated if the API was rate-limiting)")

    for title in ("expected_op", "difficulty", "dataset"):
        groups = defaultdict(list)
        for r in done:
            groups[r[title]].append(r)
        print(f"\nBy {title}:")
        print(f"  {'group':<18}{'n':>4}{'op':>9}{'exec':>9}")
        for g, rs in sorted(groups.items()):
            print(f"  {str(g):<18}{len(rs):>4}"
                  f"{pct(sum(x['op_correct'] for x in rs) / len(rs)):>9}"
                  f"{pct(sum(x['exec_correct'] for x in rs) / len(rs)):>9}")

    print("\nFailures:")
    for r in done:
        if not r["exec_correct"]:
            print(f"  {r['id']}: exp={r['expected_op']} got={r['got_op']} "
                  f"err={r.get('exec_error') or r.get('error')}")
    print(f"\nSaved {args.out}")

    if not complete:
        sys.exit(2)
    if args.min_exec_acc is not None and exec_acc < args.min_exec_acc:
        print(f"FAIL: execution accuracy {exec_acc:.3f} < {args.min_exec_acc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
