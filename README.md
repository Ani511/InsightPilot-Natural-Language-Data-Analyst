# InsightPilot — Natural-Language Data Analyst
Ask questions about a CSV in plain English and get real, deterministic data analysis with **pandas + matplotlib**, powered by a structured intent layer from the **Groq API**.

> **Important:** The included benchmark and sample dataset use the Titanic dataset. If you use your own CSV, update the benchmark questions and expected operations to match your dataset.

---

## What is InsightPilot?

InsightPilot turns natural-language questions into structured analytical intents.

Instead of asking an LLM to generate and execute arbitrary Python code, InsightPilot uses the LLM only to produce a controlled JSON intent. Your Python application then executes that intent deterministically using pandas and matplotlib.

### Pipeline

```text
User question
      ↓
Dataset profiling
      ↓
Groq LLM
      ↓
Structured JSON intent
      ↓
Deterministic pandas execution
      ↓
Result + visualization
```

For example:

```text
"What is the average fare by passenger class?"
```

is converted into an intent such as:

```json
{
  "operation": "groupby_agg",
  "target_column": "Fare",
  "group_by_column": "Pclass",
  "agg_func": "mean"
}
```

The LLM does **not** generate Python code. The application executes the structured intent itself.

---

## Features

* Natural-language data analysis
* Automatic dataset profiling
* Structured JSON intent generation
* Deterministic pandas execution
* Matplotlib visualizations
* Correlation analysis
* Distribution analysis
* Grouped aggregations
* Filtering and counting
* Top-N analysis
* Frequency analysis
* Unsupported-question detection
* Automatic outlier detection using the IQR method
* Automatic strongest-correlation detection
* Benchmarking with real Groq API calls
* Latency measurement
* Detailed benchmark results saved as JSON

---

## Supported Operations

The current intent schema supports:

| Operation          | Purpose                                             |
| ------------------ | --------------------------------------------------- |
| `aggregate`        | Calculate a statistic over the entire dataset       |
| `groupby_agg`      | Calculate statistics grouped by one or more columns |
| `filter_count`     | Count rows satisfying a condition                   |
| `filter_aggregate` | Calculate a statistic after filtering               |
| `top_n`            | Find highest/lowest N records                       |
| `value_counts`     | Find category frequencies                           |
| `correlation`      | Calculate correlation between two numeric columns   |
| `distribution`     | Analyze a numeric distribution                      |
| `unsupported`      | Gracefully reject unrelated questions               |

---

## Architecture & Safety

A key design decision is that the LLM **never executes arbitrary Python code**.

The LLM only returns a structured intent containing fields such as:

* operation
* target column
* grouping column
* filter column
* filter value
* aggregation function
* chart type
* N for top-N queries

Your Python code validates and executes that intent using pandas/matplotlib.

This makes the system easier to:

* debug
* test
* explain
* benchmark
* reproduce

---

# Installation

## 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

## 2. Create a virtual environment

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# Groq API Key

InsightPilot requires a Groq API key.

Do **not** hard-code your API key into `app.py` or `benchmark.py`.

### Windows PowerShell

```powershell
$env:GROQ_API_KEY="your-api-key"
```

### macOS / Linux

```bash
export GROQ_API_KEY="your-api-key"
```

You can verify that the variable exists in PowerShell with:

```powershell
echo $env:GROQ_API_KEY
```

Never commit your API key to GitHub.

---

# Run the Application

Start Streamlit with:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in your terminal.

Upload a CSV and ask questions about the dataset.

Example:

```text
What is the average fare by passenger class?
```

```text
How many passengers survived?
```

```text
Is there a correlation between age and fare?
```

```text
Show me the distribution of passenger ages.
```

---

# Sample Dataset

This repository includes the **Titanic dataset** as a sample dataset.

Typical Titanic columns include:

```text
PassengerId
Survived
Pclass
Name
Sex
Age
SibSp
Parch
Ticket
Fare
Cabin
Embarked
```

You can use the included dataset to test the application immediately.

If you use your own dataset, simply upload it through the Streamlit interface.

---

# Benchmark

The repository includes:

```text
benchmark.py
```

The benchmark calls the **real Groq API**, the real `get_intent()`, and the real `execute_intent()` from the application.

It is not a simulated benchmark.

The benchmark measures:

* operation classification accuracy
* end-to-end pass rate
* average latency
* minimum latency
* maximum latency

Detailed results are saved to:

```text
benchmark_results.json
```

---

## Run the Benchmark

Make sure your API key is configured:

### Windows PowerShell

```powershell
$env:GROQ_API_KEY="your-api-key"
```

Then:

```bash
python benchmark.py
```

Example output:

```text
Dataset: Titanic-Dataset.csv
Rows: 891
Columns: 12

Running 32 test questions against openai/gpt-oss-120b...

[PASS] (1.21s) 'What is the average age of passengers?' -> op=aggregate
[PASS] (0.94s) 'What is the average fare by passenger class?' -> op=groupby_agg
...

============================================================
BENCHMARK RESULTS
============================================================
Dataset:                    Titanic-Dataset.csv
Model:                      openai/gpt-oss-120b
Total questions tested:     32
Passed:                     29/32 (90.6%)
Operation classification:  93.8%
Average latency:            3.42s
Min/Max latency:            0.71s / 10.82s
============================================================
```

The numbers above are **example output only**. Run the benchmark yourself to obtain real measurements.

---

# Using the Benchmark With Your Own Dataset

The included benchmark questions are written for the Titanic dataset.

If you use another dataset, change:

```python
CSV_PATH = "Titanic-Dataset.csv"
```

to your dataset:

```python
CSV_PATH = "your_dataset.csv"
```

Then replace the questions inside:

```python
TEST_CASES
```

with questions relevant to your dataset.

Each test case has the format:

```python
(
    "your natural-language question",
    "expected_operation",
    True
)
```

For example:

```python
(
    "What is the average salary?",
    "aggregate",
    True
)
```

Another example:

```python
(
    "What is the average salary by department?",
    "groupby_agg",
    True
)
```

For an intentionally unsupported question:

```python
(
    "What is the weather today?",
    None,
    False
)
```

For unsupported questions, the model is expected to return:

```text
unsupported
```

---

# Designing Good Benchmark Questions

A useful benchmark should contain a mixture of:

### 1. Simple questions

```text
What is the average age?
```

### 2. Grouped questions

```text
What is the average salary by department?
```

### 3. Filtering questions

```text
How many customers are from California?
```

### 4. Filtered aggregations

```text
What is the average salary of employees in Engineering?
```

### 5. Ranking questions

```text
Show the 10 highest salaries.
```

### 6. Correlation questions

```text
Is there a correlation between experience and salary?
```

### 7. Distribution questions

```text
Show the distribution of customer ages.
```

### 8. Unsupported questions

```text
Tell me a joke.
```

This provides a better evaluation of the natural-language intent layer than testing only simple questions.

---

# Understanding the Benchmark Metrics

## Operation Classification

Measures whether the LLM selected the expected analytical operation.

For example:

```text
Expected: groupby_agg
Got:      groupby_agg
```

counts as correct.

---

## End-to-End Pass Rate

A test passes when:

1. the correct operation is selected, and
2. the deterministic execution succeeds.

For unsupported questions, the expected behavior is graceful rejection.

---

## Latency

Latency measures the time spent obtaining the intent from the Groq API.

The benchmark reports:

```text
Average latency
Minimum latency
Maximum latency
```

Latency can vary between requests because it depends on API/network conditions and model response time.

---

# Example Benchmark Categories

The included Titanic benchmark contains tests for:

```text
Aggregation
Grouping
Filtering
Ranking
Correlation
Distribution
Unsupported queries
Multi-condition analysis
```

This makes it useful for evaluating the intent parser across different types of natural-language questions.

---

# Project Structure

```text
InsightPilot/
│
├── app.py
├── benchmark.py
├── benchmark_results.json
├── Titanic-Dataset.csv
├── requirements.txt
├── README.md
└── .gitignore
```

`benchmark_results.json` is generated after running the benchmark and does not need to be committed.

---

# Why Structured Intent?

A common approach to natural-language data analysis is:

```text
User question
      ↓
LLM generates Python
      ↓
exec()
      ↓
Result
```

This can introduce unnecessary risks and makes the execution path harder to control.

InsightPilot instead uses:

```text
User question
      ↓
LLM generates structured intent
      ↓
Application validates intent
      ↓
Known pandas operation
      ↓
Result
```

The LLM therefore decides **what analysis is requested**, while the application decides **how that analysis is executed**.

---

# Limitations

The current system supports a predefined set of analytical operations.

It is not intended to answer arbitrary questions about a dataset.

For example, complex operations that are not represented in the intent schema may be classified as:

```text
unsupported
```

The benchmark should therefore be customized when using a new dataset or extending the application with new operations.

---

# Possible Improvements

Future extensions could include:

* More analytical operations
* Date/time analysis
* Pivot tables
* Multi-step analytical queries
* Better numerical answer validation
* Ground-truth result checking
* Larger benchmark suites
* Confidence scoring
* Caching repeated questions
* More visualization types
* Automatic benchmark generation
* Dataset-specific semantic descriptions

---

# Project Philosophy

InsightPilot is designed around three principles:

### 1. Natural language

Users should be able to ask analytical questions without writing pandas code.

### 2. Controlled execution

The LLM should not generate arbitrary executable Python.

### 3. Explainability

Every question is converted into a small structured intent that can be inspected, debugged, and evaluated.

---
