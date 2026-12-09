"""
InsightPilot — Natural-Language Data Analyst
----------------------------------------------
Upload any CSV. Ask a question in plain English. The app:

  1. Profiles the dataset (dtypes, nulls, basic stats) — pure pandas, no LLM.
  2. Sends the question + column schema to an LLM, which returns a SMALL
     STRUCTURED JSON "intent" (operation, columns, filters, chart type) —
     NOT arbitrary code. This is the key design choice: the LLM never
     executes code on your machine. It only fills in a schema you control.
  3. YOUR Python (not the LLM) executes that intent deterministically with
     pandas/matplotlib and returns a chart + numeric result.
  4. Runs automatic outlier detection (IQR method) and correlation scanning
     as a standalone "Smart Insights" panel — real, explainable statistics,
     not LLM-generated text.

Why structured-intent instead of "LLM writes Python and I exec() it"
(the common tutorial pattern):
  - No sandboxing / arbitrary code execution needed -> nothing can break
  - Fully deterministic and debuggable: same intent always gives same result
  - You can explain and defend every line of the execution path in an interview

Run:
    pip install streamlit pandas matplotlib groq scipy
    streamlit run app.py

Free Groq API key (no card needed): https://console.groq.com/keys
"""

import json
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq

st.set_page_config(page_title="InsightPilot")
st.title("InsightPilot: Natural-Language Data Analyst")
st.caption("Upload a CSV, ask questions in plain English, get real pandas-computed answers.")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Groq API Key", type="password",
                             help="Free key: https://console.groq.com/keys")
    model_name = st.selectbox("Model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])

if "df" not in st.session_state:
    st.session_state.df = None


# ---------------- Step 1: deterministic profiling ----------------
def profile_dataset(df: pd.DataFrame) -> dict:
    """Pure-pandas profiling. No LLM involved."""
    profile = {"n_rows": len(df), "columns": {}}
    for col in df.columns:
        col_data = df[col]
        info = {"dtype": str(col_data.dtype), "n_missing": int(col_data.isna().sum())}
        if pd.api.types.is_numeric_dtype(col_data):
            info["type"] = "numeric"
            info["min"] = float(col_data.min())
            info["max"] = float(col_data.max())
            info["mean"] = round(float(col_data.mean()), 2)
        else:
            info["type"] = "categorical"
            info["n_unique"] = int(col_data.nunique())
            info["top_values"] = col_data.value_counts().head(5).index.tolist()
        profile["columns"][col] = info
    return profile


# ---------------- Step 2: LLM fills a structured intent (NOT free code) ----------------
INTENT_SCHEMA = """
Return ONLY a JSON object with this exact shape, no prose,
no markdown fences:
{
  "operation": "aggregate" | "groupby_agg" | "filter_count" |
                "filter_aggregate" | "top_n" | "value_counts" |
                "correlation" | "distribution" | "unsupported",

  "target_column": "<numeric column to analyze, or null>",
  "group_by_column": "<categorical column OR list of 1-2 columns, or null>",
  "second_column": "<second numeric column, only for correlation, or null>",
  "agg_func": "mean" | "sum" | "count" | "max" | "min" | null,
  "filter_column": "<column to filter on, or null>",
  "filter_value": "<value to filter for, or null>",
  "filter_op": "==" | "!=" | "<" | ">" | "<=" | ">=" | null,
  "sort_order": "desc" | "asc" | null,
  "chart_type": "bar" | "line" | "hist" | "scatter" | "none",
  "n": <integer, only for top_n, else null>,
  "explanation": "<one short sentence>"
}

RULES:

1. aggregate:
   Use when calculating one statistic over the entire dataset.
   Examples:
   - average age
   - maximum fare
   - total passengers
   - minimum age

2. groupby_agg:
   Use when the question explicitly asks for a statistic
   broken down by one or more categories.
   Examples:
   - average fare by class
   - survival rate by sex
   - average age by class and sex

3. filter_count:
   Use when the question asks how many rows satisfy a condition.
   Examples:
   - how many females
   - how many survived
   - how many passengers were in first class

4. filter_aggregate:
   Use when a statistic is calculated AFTER filtering.
   Examples:
   - average age of survivors
   - average fare for females
   - maximum fare among first-class passengers

5. top_n:
   Use for highest/lowest/top/bottom N numeric records.

6. value_counts:
   Use for most common/frequency/count of categorical values.

7. correlation:
   Use only when comparing the relationship between TWO numeric columns.

8. distribution:
   Use for histogram/distribution questions.

9. unsupported:
   Use when the question is unrelated to the dataset or cannot
   be answered using the available operations.

10. Never force an unsupported question into distribution.

11. Only use column names that actually exist in the dataset schema.

12. For survival rate:
   If Survived is a binary 0/1 numeric column, use mean aggregation
   because the mean represents the survival proportion.

13. For "by X", X should normally be group_by_column.

14. For "of survivors", "among females", "for first class", etc.,
   use filter_column/filter_value.
15. For comparisons (under, below, over, at least, more than), set filter_op
    to the matching operator and put ONLY the number in filter_value.
    For plain equality use "==".

16. For top_n, set sort_order "desc" for highest/largest/most and "asc"
    for lowest/smallest/least.
"""

def get_intent(client: Groq, model: str, question: str, profile: dict) -> dict:
    system_prompt = (
        "You are a data-analysis intent parser. You NEVER write Python code. "
        "You only fill in a JSON schema describing what analysis to run. "
        f"Dataset schema: {json.dumps(profile)}\n\n{INTENT_SCHEMA}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


# ---------------- Step 3: YOUR deterministic execution engine ----------------
import operator
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
       ">": operator.gt, "<=": operator.le, ">=": operator.ge}

def build_mask(df, col, val, op="=="):
    """Boolean mask for a filter. Returns None if the filter can't be applied."""
    op = op or "=="
    if op not in OPS or col not in df.columns:
        return None
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):
        try:
            return OPS[op](s, float(val))
        except (TypeError, ValueError):
            return None
    if op in ("==", "!="):
        return OPS[op](s.astype(str).str.lower(), str(val).lower())
    return None

def execute_intent(df: pd.DataFrame, intent: dict):
    op = intent.get("operation")
    target = intent.get("target_column")
    group_by = intent.get("group_by_column")
    agg = intent.get("agg_func") or "mean"
    chart_type = intent.get("chart_type", "none")

    fig = None
    result = None

    if op == "aggregate" and target:
        if target in df.columns:
            result = df[target].agg(agg)

    elif op == "filter_aggregate":
        col, val = intent.get("filter_column"), intent.get("filter_value")
        if col in df.columns and target in df.columns:
            mask = build_mask(df, col, val, intent.get("filter_op"))
            if mask is not None:
                result = df[mask][target].agg(agg)
    elif op == "value_counts":
        col = target or (group_by[0] if isinstance(group_by, list) and group_by else group_by)
        if col in df.columns:
            result = df[col].value_counts()
    elif op == "top_n" and target in df.columns:
        n = int(intent.get("n") or 5)
        s = df[target].dropna()
        result = s.nsmallest(n) if intent.get("sort_order") == "asc" else s.nlargest(n)

    elif op == "groupby_agg" and group_by and target:
        # group_by may be a single column name (str) or a list of columns
        group_cols = group_by if isinstance(group_by, list) else [group_by]
        group_cols = [c for c in group_cols if c in df.columns]  # drop invalid names
        if group_cols and target in df.columns:
            result = df.groupby(group_cols)[target].agg(agg).sort_values(ascending=False)
            if chart_type in ("bar", "line"):
                fig, ax = plt.subplots()
                if len(group_cols) > 1:
                    # unstack the second grouping factor into separate bars/lines
                    plot_data = result.unstack(level=-1)
                    plot_data.plot(kind="bar" if chart_type == "bar" else "line", ax=ax)
                else:
                    result.plot(kind="bar" if chart_type == "bar" else "line", ax=ax)
                ax.set_ylabel(f"{agg}({target})")
                plt.xticks(rotation=45, ha="right")

    elif op == "correlation" and target:
        second = intent.get("second_column") or group_by  # fallback for older intents
        if second and second in df.columns and target in df.columns:
            result = df[[target, second]].corr().iloc[0, 1]
            if chart_type == "scatter":
                fig, ax = plt.subplots()
                ax.scatter(df[second], df[target], alpha=0.5)
                ax.set_xlabel(second)
                ax.set_ylabel(target)

    elif op == "distribution" and target:
        result = df[target].describe()
        if chart_type in ("hist", "none"):
            fig, ax = plt.subplots()
            df[target].hist(ax=ax, bins=20)
            ax.set_xlabel(target)

    elif (op == "filter_count"
          and intent.get("filter_column") in df.columns
          and intent.get("filter_value") is not None):
        mask = build_mask(df, intent["filter_column"], intent["filter_value"],
                          intent.get("filter_op"))
        if mask is not None:
            result = int(mask.sum())
    return result, fig


# ---------------- Step 4: standalone statistical insights (no LLM) ----------------
def smart_insights(df: pd.DataFrame) -> list[str]:
    insights = []
    numeric_cols = df.select_dtypes(include="number").columns

    # Outlier detection via IQR
    for col in numeric_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        if n_outliers > 0:
            insights.append(f"**{col}**: {n_outliers} outlier(s) detected (IQR method).")

    # Strongest correlation pair
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr().abs()
        # Only look at the upper triangle (excludes diagonal + duplicate pairs)
        import numpy as np
        mask = pd.DataFrame(
            np.triu(np.ones(corr.shape), k=1).astype(bool),
            index=corr.index, columns=corr.columns,
        )
        pairs = corr.where(mask).stack()
        max_pair = pairs.idxmax()
        max_val = pairs.max()
        if max_val > 0.4:
            insights.append(
                f"**{max_pair[0]}** and **{max_pair[1]}** are correlated "
                f"(r = {max_val:.2f})."
            )

    if not insights:
        insights.append("No strong outliers or correlations detected.")
    return insights


# ---------------- UI flow ----------------
uploaded = st.file_uploader("Upload a CSV", type="csv")
if uploaded is not None:
    st.session_state.df = pd.read_csv(uploaded)

if st.session_state.df is not None:
    df = st.session_state.df
    st.write("Preview:")
    st.dataframe(df.head())

    with st.expander("Smart Insights (automatic, no LLM)"):
        for line in smart_insights(df):
            st.markdown("- " + line)

    st.divider()
    question = st.text_input("Ask a question about your data",
                              "What is the average total_bill by day?")

    if st.button("Analyze"):
        if not api_key:
            st.error("Enter your Groq API key in the sidebar.")
        else:
            profile = profile_dataset(df)
            client = Groq(api_key=api_key)
            with st.spinner("Parsing your question into a structured query..."):
                intent = get_intent(client, model_name, question, profile)

            st.write("**Interpreted as:**", intent.get("explanation", ""))
            with st.expander("Raw structured intent (what the LLM actually returned)"):
                st.json(intent)

            result, fig = execute_intent(df, intent)

            if result is not None:
                st.write("**Result:**")
                if isinstance(result, (pd.Series, pd.DataFrame)):
                    st.dataframe(result)
                else:
                    st.write(result)
            else:
                st.warning(
                    "Could not map this question to a supported analysis. "
                    "Check the 'Raw structured intent' above — likely a required "
                    "field (target_column / second_column / group_by_column) came back null."
                )

            if fig is not None:
                st.pyplot(fig)