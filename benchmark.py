"""
benchmark.py — Run this against your own app to get REAL numbers for your CV.
Not simulated. It calls the actual Groq API and your actual execute_intent().

Usage:
    python benchmark.py

Edit TEST_CASES below to match your dataset's real column names before running.
"""

import time
import json
from groq import Groq
import pandas as pd

# ---- CONFIG: edit these ----
API_KEY = "{Your API KEY}"
MODEL = "openai/gpt-oss-120b"
CSV_PATH = "Titanic-Dataset.csv" 
# ---- Test cases: (question, expected_operation, is_answerable) ----
# Fill in ~15-25 of these. Mix of clear questions (should succeed) and
# deliberately vague/out-of-scope ones (should gracefully fail, not crash).
TEST_CASES = [
    # ---- Basic aggregation ----
    ("What is the average age of passengers?", "aggregate", True),
    ("What is the average fare paid by passengers?", "aggregate", True),
    ("What was the survival rate?", "aggregate", True),

    # ---- Grouping ----
    ("What is the average fare by passenger class?", "groupby_agg", True),
    ("What is the survival rate by passenger class?", "groupby_agg", True),
    ("What is the average age by sex?", "groupby_agg", True),
    ("How many passengers were in each passenger class?", "groupby_agg", True),
    ("What is the average fare grouped by sex and passenger class?", "groupby_agg", True),

    # ---- Filtering / counting ----
    ("How many passengers were female?", "filter_count", True),
    ("How many passengers survived?", "filter_count", True),
    ("How many passengers were in first class?", "filter_count", True),
    ("How many passengers were under 18 years old?", "filter_count", True),

    # ---- Ranking ----
    ("Show the 5 passengers who paid the highest fares", "top_n", True),
    ("Show the 10 oldest passengers", "top_n", True),

    # ---- Correlation ----
    ("Is there a correlation between age and fare?", "correlation", True),
    ("Is there a correlation between passenger class and fare?", "correlation", True),

    # ---- Distribution ----
    ("Show me the distribution of passenger ages", "distribution", True),
    ("Show me the distribution of fares", "distribution", True),

    # ---- Out of scope / graceful failure ----
    ("What's the weather today?", None, False),
    ("Tell me a joke about the Titanic", None, False),
    ("Compare the average fare of survivors and non-survivors", "groupby_agg", True),
    ("What percentage of female passengers survived?", "groupby_agg", True),
    ("What percentage of male passengers survived?", "groupby_agg", True),
    ("How many passengers survived in each class?", "groupby_agg", True),
    ("What is the average age of survivors?", "filter_aggregate", True),
    ("What is the average fare for passengers who survived?", "filter_aggregate", True),
    ("How many passengers were traveling alone?", "filter_count", True),
    ("What is the survival rate for passengers in first class?", "filter_aggregate", True),
    ("What is the most common passenger class?", "value_counts", True),
    ("What are the 5 most expensive fares?", "top_n", True),
    ("Analyze the relationship between age and survival", "correlation", True),
    ("Give me a histogram of passenger ages", "distribution", True),
]

# ---- Import your actual app functions ----
# ---- Import your actual app functions ----
from app import profile_dataset, execute_intent, get_intent

df = pd.read_csv(CSV_PATH)
profile = profile_dataset(df)
client = Groq(api_key=API_KEY)

results = []
latencies = []

print(f"Running {len(TEST_CASES)} test questions against {MODEL}...\n")

for question, expected_op, should_succeed in TEST_CASES:
    start = time.time()
    try:
        intent = get_intent(client, MODEL, question, profile)
        elapsed = time.time() - start
        latencies.append(elapsed)

        got_op = intent.get("operation")

        # Check whether the LLM chose the correct operation
        if expected_op is None:
            # Unsupported questions must explicitly return "unsupported"
            op_correct = (got_op == "unsupported")
        else:
            op_correct = (got_op == expected_op)

        result, fig = execute_intent(df, intent)
        executed_ok = result is not None

        # For supported questions:
        #   execution must succeed
        #
        # For unsupported questions:
        #   execution should NOT produce a result
        pass_result = (
            op_correct
            and executed_ok == should_succeed
        )

        results.append({
            "question": question,
            "expected_op": expected_op,
            "got_op": got_op,
            "op_correct": op_correct,
            "executed_ok": executed_ok,
            "latency_s": round(elapsed, 2),
            "pass": pass_result,
        })

        status = "PASS" if pass_result else "FAIL"

        print(
            f"[{status}] ({elapsed:.2f}s) "
            f"'{question}' -> op={got_op}"
        )

    except Exception as e:
        elapsed = time.time() - start
        latencies.append(elapsed)
        results.append({
            "question": question, "expected_op": expected_op, "got_op": None,
            "op_correct": False, "executed_ok": False, "latency_s": round(elapsed, 2),
            "pass": False, "error": str(e),
        })
        print(f"[ERROR] ({elapsed:.2f}s) '{question}' -> {e}")

# ---- Summary ----
n = len(results)
n_pass = sum(r["pass"] for r in results)
op_acc = sum(r["op_correct"] for r in results) / n * 100
avg_latency = sum(latencies) / len(latencies)

print("\n" + "=" * 50)
print(f"Total questions tested:     {n}")
print(f"Passed:                     {n_pass}/{n} ({n_pass/n*100:.0f}%)")
print(f"Operation classification:  {op_acc:.0f}% correct")
print(f"Avg latency:                {avg_latency:.2f}s")
print(f"Min/Max latency:            {min(latencies):.2f}s / {max(latencies):.2f}s")
print("=" * 50)

with open("benchmark_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nFull results saved to benchmark_results.json")