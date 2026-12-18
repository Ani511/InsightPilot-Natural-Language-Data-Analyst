# InsightPilot: Natural-Language Data Analyst

Ask questions about a CSV in plain English and get **deterministic, verifiable** pandas answers.
The LLM never writes or executes code. It only fills a small JSON *intent*; the application validates and executes it.

```
question -> dataset profile -> LLM (JSON intent) -> validation -> deterministic pandas -> result + chart
```

Example: "Churn rate by contract length for female customers only" becomes

```json
{"operation": "groupby_agg", "target_column": "Churn", "group_by_column": "Contract Length",
 "agg_func": "mean", "filters": [{"column": "Gender", "op": "==", "value": "Female"}]}
```

## Why structured intents

- **Safe:** no `exec()`, nothing to sandbox.
- **Debuggable:** every answer comes with the intent that produced it.
- **Testable:** intents and results can be compared to ground truth, which is what the evaluation below does.
- **Fails loudly:** an intent that cannot be run faithfully raises `IntentError` instead of returning an approximate answer.

## Supported operations

`aggregate` (mean/sum/count/max/min/median/std), `groupby_agg`, `filter_count`, `filter_aggregate`, `top_n`,
`value_counts`, `correlation`, `distribution`, `unsupported`.
Any operation accepts one or more AND-combined filters (`== != < > <= >=`).

## Evaluation

Execution accuracy = the engine's result matches the result of **independently written gold pandas code**
(numeric tolerance 1e-3). Operation and field accuracy are reported separately.

Golden set: **125 questions** over 3 datasets (Titanic 891 rows, Housing 545 rows, Customer Churn 440,833 rows),
tagged easy / medium / hard, including unsupported and missing-column questions.

| Metric (gpt-oss-120b via Groq, temperature 0) | Result |
|---|---|
| Execution accuracy, dev set (v2, current) | **97.6%** (122/125) |
| Execution accuracy, held-out set (36 questions, written after the v2 design freeze, run once) | **100%** (36/36) |
| Execution accuracy (v1, earlier engine, same 125 questions) | 85.6% |
| Operation accuracy | 98.4% |
| Field accuracy | 98.2% |

By dataset: Churn 97.7% (44), Housing 100% (39), Titanic 95.2% (42).
By difficulty: easy 100% (46), medium 95.5% (67), hard 100% (12).

The 3 remaining failures (`eval_v2_final.json`): the model picked the `Ticket` column for "priciest tickets"; read
"recorded age" as a filter; and answered "customer income" (a column that does not exist) with an aggregate.

What changed from v1 to v2: filters now apply to every operation (v1 silently ignored them on grouped and ranked
queries, producing wrong answers), multiple filters, `median`, explicit errors, and prompt rules for
value_counts, single extrema and summary statistics.

**Caveat:** the 125-question set was used during development (failures guided the fixes), so 97.6% is a development-set number. The 36-question held-out set was written after the design was frozen, run once, and not used for tuning; but it is small (95% confidence interval roughly 90-100%) and its author already knew the earlier failure modes, so it is not a fully blind test. Latency is not reported because the free API tier rate-limited the runs.

## Run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY="..."            # PowerShell: $env:GROQ_API_KEY="..."
streamlit run app.py
```

Reproduce the evaluation (datasets go in `datasets/`):

```bash
python validate_golden.py --golden golden.jsonl --data-dir datasets --show   # checks gold code, no API needed
python run_eval.py --golden golden.jsonl --sleep 2                           # full run
python run_eval.py --resume                                                   # reuse saved intents, re-grade for free
```

`run_eval.py` excludes API errors (rate limits) from accuracy, stops cleanly on the daily token limit, and merges
results into `eval_results.json`.

Datasets: Titanic (included), [Housing Prices](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)
saved as `datasets/housing.csv`, [Customer Churn](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset)
saved as `datasets/churn.csv`.

## Project structure

```
core.py              engine: profiling, intent schema, get_intent, execute_intent (no UI dependency)
app.py               Streamlit UI
run_eval.py          golden-set evaluation harness
validate_golden.py   runs every gold_code on the real data (no LLM)
golden.jsonl         125 development questions with expected intents and gold pandas code
golden_heldout.jsonl 36 held-out questions (run once, not used for tuning)
eval_baseline_v0.json, eval_v1_fixed.json, eval_v2_final.json, eval_heldout.json   result snapshots
```

## Limitations

- One table at a time (no joins yet); filters are AND-only.
- Fixed set of operations; anything else is classified `unsupported`.
- The model can still choose a wrong but existing column or map a missing concept to a real column;
  always check the displayed intent.
- Evaluated on one model and three datasets; not yet compared against a plain text-to-SQL/pandas baseline.
