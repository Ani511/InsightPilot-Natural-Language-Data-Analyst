"""
benchmark.py — Evaluate InsightPilot on real datasets.

This benchmark:
- Calls the real Groq API.
- Uses the real get_intent() from app.py.
- Uses the real execute_intent() from app.py.
- Measures operation-classification accuracy.
- Measures end-to-end pass rate.
- Measures API latency.
- Saves detailed results to benchmark_results.json.

QUICK START
-----------
1. Install dependencies:
       pip install -r requirements.txt

2. Set your Groq API key.

   Windows PowerShell:
       $env:GROQ_API_KEY="your-api-key"

   macOS/Linux:
       export GROQ_API_KEY="your-api-key"

3. Put your CSV in this directory.

4. Update:
       CSV_PATH
       TEST_CASES

   TEST_CASES must match the columns and capabilities of your dataset.

5. Run:
       python benchmark.py

IMPORTANT
---------
The sample test cases below are written for Titanic-Dataset.csv.

If you use a different dataset, replace the questions and expected
operations with questions that can actually be answered using your data.
"""

import json
import os
import time

import pandas as pd
from groq import Groq

from app import profile_dataset, execute_intent, get_intent


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "openai/gpt-oss-120b"

# Change this if you use another dataset.
CSV_PATH = "Titanic-Dataset.csv"

API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY is not set.\n\n"
        "Windows PowerShell:\n"
        '    $env:GROQ_API_KEY="your-api-key"\n\n'
        "Then run:\n"
        "    python benchmark.py"
    )


# ============================================================
# TEST CASES
# ============================================================
#
# Format:
#
#   (question, expected_operation, should_succeed)
#
# expected_operation must match one of the operations supported
# by app.py.
#
# Use expected_operation=None for intentionally unsupported
# questions. In that case, the model is expected to return
# operation="unsupported".
#
# These examples use Titanic-Dataset.csv.
# Replace them when benchmarking another dataset.
# ============================================================

TEST_CASES = [

    
    ("What is the average age of passengers?", "aggregate", True),
    ("What is the average fare paid by passengers?", "aggregate", True),
    ("What was the survival rate?", "aggregate", True),

    
    ("What is the average fare by passenger class?", "groupby_agg", True),
    ("What is the survival rate by passenger class?", "groupby_agg", True),
    ("What is the average age by sex?", "groupby_agg", True),
    ("How many passengers were in each passenger class?", "groupby_agg", True),
    (
        "What is the average fare grouped by sex and passenger class?",
        "groupby_agg",
        True,
    ),

    
    ("How many passengers were female?", "filter_count", True),
    ("How many passengers survived?", "filter_count", True),
    ("How many passengers were in first class?", "filter_count", True),
    ("How many passengers were under 18 years old?", "filter_count", True),

    
    ("Show the 5 passengers who paid the highest fares", "top_n", True),
    ("Show the 10 oldest passengers", "top_n", True),

    ("Is there a correlation between age and fare?", "correlation", True),
    ("Is there a correlation between passenger class and fare?", "correlation", True),

    
    ("Show me the distribution of passenger ages", "distribution", True),
    ("Show me the distribution of fares", "distribution", True),

    
    ("What's the weather today?", None, False),
    ("Tell me a joke about the Titanic", None, False),

    
    (
        "Compare the average fare of survivors and non-survivors",
        "groupby_agg",
        True,
    ),
    (
        "What percentage of female passengers survived?",
        "groupby_agg",
        True,
    ),
    (
        "What percentage of male passengers survived?",
        "groupby_agg",
        True,
    ),
    (
        "How many passengers survived in each class?",
        "groupby_agg",
        True,
    ),
    (
        "What is the average age of survivors?",
        "filter_aggregate",
        True,
    ),
    (
        "What is the average fare for passengers who survived?",
        "filter_aggregate",
        True,
    ),
    (
        "How many passengers were traveling alone?",
        "filter_count",
        True,
    ),
    (
        "What is the survival rate for passengers in first class?",
        "filter_aggregate",
        True,
    ),
    (
        "What is the most common passenger class?",
        "value_counts",
        True,
    ),
    (
        "What are the 5 most expensive fares?",
        "top_n",
        True,
    ),
    (
        "Analyze the relationship between age and survival",
        "correlation",
        True,
    ),
    (
        "Give me a histogram of passenger ages",
        "distribution",
        True,
    ),
]



if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {CSV_PATH}\n"
        "Make sure the CSV exists in the project directory "
        "or update CSV_PATH in benchmark.py."
    )

df = pd.read_csv(CSV_PATH)

print(f"Dataset: {CSV_PATH}")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"Columns: {list(df.columns)}")
print()


# INITIALIZE

profile = profile_dataset(df)
client = Groq(api_key=API_KEY)

results = []
latencies = []

print(
    f"Running {len(TEST_CASES)} test questions "
    f"against {MODEL}...\n"
)


# RUN BENCHMARK

for question, expected_op, should_succeed in TEST_CASES:

    start = time.time()

    try:
        # 1. LLM intent classification
        intent = get_intent(
            client,
            MODEL,
            question,
            profile,
        )

        elapsed = time.time() - start
        latencies.append(elapsed)

        got_op = intent.get("operation")

        # 2. Operation classification accuracy
        if expected_op is None:
           
            op_correct = (got_op == "unsupported")
        else:
            op_correct = (got_op == expected_op)

        # 3. Deterministic execution
        result, fig = execute_intent(df, intent)

        executed_ok = result is not None

        # 4. End-to-end pass
        #
        # Answerable question:
        #     execution must succeed
        #
        # Unsupported question:
        #     execution must return None
        # ----------------------------------------------------
        pass_result = (
            op_correct
            and executed_ok == should_succeed
        )

        record = {
            "question": question,
            "expected_op": expected_op,
            "got_op": got_op,
            "op_correct": op_correct,
            "executed_ok": executed_ok,
            "latency_s": round(elapsed, 2),
            "pass": pass_result,
        }

        # Keep the actual intent for debugging.
        record["intent"] = intent

        results.append(record)

        status = "PASS" if pass_result else "FAIL"

        print(
            f"[{status}] "
            f"({elapsed:.2f}s) "
            f"'{question}' -> op={got_op}"
        )

        # Helpful debugging information for failures.
        if not pass_result:
            print(
                f"       Expected: {expected_op} | "
                f"Got: {got_op} | "
                f"Executed: {executed_ok}"
            )

    except Exception as e:

        elapsed = time.time() - start
        latencies.append(elapsed)

        results.append({
            "question": question,
            "expected_op": expected_op,
            "got_op": None,
            "op_correct": False,
            "executed_ok": False,
            "latency_s": round(elapsed, 2),
            "pass": False,
            "error": str(e),
        })

        print(
            f"[ERROR] "
            f"({elapsed:.2f}s) "
            f"'{question}' -> {e}"
        )



n = len(results)

n_pass = sum(
    r["pass"]
    for r in results
)

n_op_correct = sum(
    r["op_correct"]
    for r in results
)

op_accuracy = (
    n_op_correct / n * 100
    if n
    else 0
)

pass_rate = (
    n_pass / n * 100
    if n
    else 0
)

avg_latency = (
    sum(latencies) / len(latencies)
    if latencies
    else 0
)

min_latency = min(latencies) if latencies else 0
max_latency = max(latencies) if latencies else 0


print("\n" + "=" * 60)
print("BENCHMARK RESULTS")
print("=" * 60)

print(f"Dataset:                    {CSV_PATH}")
print(f"Model:                      {MODEL}")
print(f"Total questions tested:     {n}")
print(
    f"Passed:                     "
    f"{n_pass}/{n} ({pass_rate:.1f}%)"
)
print(
    f"Operation classification:  "
    f"{op_accuracy:.1f}%"
)
print(f"Average latency:            {avg_latency:.2f}s")
print(
    f"Min/Max latency:            "
    f"{min_latency:.2f}s / {max_latency:.2f}s"
)

print("=" * 60)


# SAVE DETAILED RESULTS

with open(
    "benchmark_results.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False,
    )

print(
    "\nDetailed results saved to "
    "benchmark_results.json"
)
