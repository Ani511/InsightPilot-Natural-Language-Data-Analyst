"""
core.py - InsightPilot engine (no Streamlit import, so eval/CI stays clean).

LLM -> structured JSON intent -> deterministic pandas execution.
Changes vs v1: generic multi-filter support ("filters" list applied to EVERY operation),
median/std, explicit IntentError instead of silent None/ignored fields.

Changes vs v2 (this version):
  * isnull / notnull filter ops; "== None" / "!= None" are normalised to them.
  * Numeric-only operations (top_n, correlation, distribution, mean/sum/median/std/min/max)
    now raise a clear IntentError if the chosen column is not numeric, instead of a raw TypeError.
  * groupby_agg no longer silently drops group-by columns that do not exist.
  * Prompt rules for: counting recorded values, picking measure columns (not IDs/text),
    and refusing to substitute a loosely related column for a concept that is not in the data.
"""
import json
import operator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class IntentError(Exception):
    """Raised when an intent cannot be executed faithfully (never silently approximate)."""


AGGS = {"mean", "sum", "count", "max", "min", "median", "std"}
NUMERIC_AGGS = AGGS - {"count"}          # count works on any dtype, the rest need numbers
OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
       ">": operator.gt, "<=": operator.le, ">=": operator.ge}
NULL_OPS = {"isnull", "notnull"}
NULL_TOKENS = {"none", "null", "nan"}


# ---------------- profiling (no LLM) ----------------
def profile_dataset(df: pd.DataFrame) -> dict:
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


# ---------------- LLM intent schema ----------------
INTENT_SCHEMA = """
Return ONLY a JSON object with this exact shape, no prose, no markdown fences:
{
  "operation": "aggregate" | "groupby_agg" | "filter_count" | "filter_aggregate" |
               "top_n" | "value_counts" | "correlation" | "distribution" | "unsupported",
  "target_column": "<column to analyze, or null>",
  "group_by_column": "<column OR list of 1-2 columns, or null>",
  "second_column": "<second numeric column, only for correlation, or null>",
  "agg_func": "mean" | "sum" | "count" | "max" | "min" | "median" | "std" | null,
  "filters": [ {"column": "<column>", "op": "==" | "!=" | "<" | ">" | "<=" | ">=" | "isnull" | "notnull", "value": <value, or null for isnull/notnull>} ],
  "sort_order": "desc" | "asc" | null,
  "n": <integer, only for top_n, else null>,
  "chart_type": "bar" | "line" | "hist" | "scatter" | "none",
  "explanation": "<one short sentence>"
}
"filters" is a list (use [] when there is no condition). ALL conditions in the question go in it;
they are combined with AND.

RULES:
1. aggregate: ONE statistic of a column over all rows (or over the rows left by filters).
   A single overall maximum, minimum, median, average or total is ALWAYS aggregate, never top_n.
2. groupby_agg: a statistic of target_column broken down by category column(s) in group_by_column.
3. filter_count: how many rows satisfy the conditions in filters (target_column null).
4. filter_aggregate: a statistic of target_column over the rows left by filters
   (an aggregate with filters is also fine).
5. top_n: a ranked list of N records (the question asks to list/show/rank several rows).
   Set sort_order "desc" for highest/largest/most/longest and "asc" for lowest/smallest/youngest.
6. value_counts: how many rows fall in EACH category / frequency / most common value.
   ALWAYS put the categorical column in target_column (never leave it null).
7. correlation: relationship between TWO numeric columns (target_column and second_column).
8. distribution: histogram, distribution, spread, "summary statistics" or "describe" of one numeric column.
9. unsupported: unrelated to the data, asks for prediction/forecasting, or needs a column that
   does not exist. Never force such a question into another operation.
10. Only use column names that exist in the schema. Copy them exactly.
11. "by X" / "for each X" / "per X" -> group_by_column. "among / only for / who / that have / over / under"
    -> filters. Operations other than filter_count also accept filters (e.g. groupby_agg with a filter).
12. For comparisons (under, over, at least, more than...) use the matching op and put only the number in value.
    For categorical equality use "==" and the exact category value shown in top_values.
13. For a 0/1 column, "rate / share / fraction / percentage" means mean of that column
    (use aggregate or groupby_agg with agg_func mean); "how many" with that column = filter_count with value 1.
14. Missing values: "how many have a recorded / known / non-missing X" = aggregate with agg_func "count"
    on X (count ignores missing values). To test missing-ness together with other conditions use the filter ops
    "isnull" / "notnull". NEVER write null, None or NaN as a value with "==" or "!=".
15. Measure columns: for highest / lowest / most expensive / cheapest / largest / smallest and for any
    mean, sum, median, std, correlation or distribution, target_column must be a NUMERIC column that measures
    the quantity asked about (an amount, price, size, count, age ...). Never use an identifier or text column
    (IDs, names, codes, ticket or reference numbers) for these, even if its name resembles a word in the question.
16. No substitutes: use a column only if it measures the same concept the question asks about.
    A merely related column is NOT a match (e.g. asking about "weight" when only "height" exists, or about
    a region when there is no location column). If the concept has no matching column, answer "unsupported".
"""


def get_intent(client, model: str, question: str, profile: dict, reasoning_effort=None) -> dict:
    system_prompt = (
        "You are a data-analysis intent parser. You NEVER write Python code. "
        "You only fill in a JSON schema describing what analysis to run. "
        f"Dataset schema: {json.dumps(profile)}\n\n{INTENT_SCHEMA}"
    )
    extra = {"extra_body": {"reasoning_effort": reasoning_effort}} if reasoning_effort else {}
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": question}],
        temperature=0,
        response_format={"type": "json_object"},
        **extra,
    )
    return json.loads(resp.choices[0].message.content)


# ---------------- deterministic execution ----------------
def get_filters(intent: dict):
    """Return [(column, op, value)]. Accepts the new `filters` list and legacy filter_* fields."""
    out = []
    fl = intent.get("filters")
    if isinstance(fl, list) and fl:
        for f in fl:
            if isinstance(f, dict) and f.get("column") is not None:
                out.append((f["column"], f.get("op") or "==", f.get("value")))
        return out
    col = intent.get("filter_column")
    if col is not None and intent.get("filter_value") is not None:
        out.append((col, intent.get("filter_op") or "==", intent["filter_value"]))
    return out


def _is_null_token(val) -> bool:
    return val is None or str(val).strip().lower() in NULL_TOKENS


def build_mask(df, col, val, op="=="):
    op = op or "=="
    if col not in df.columns:
        return None
    s = df[col]

    # explicit missing-value ops
    if op == "isnull":
        return s.isna()
    if op == "notnull":
        return s.notna()

    # "== None" / "!= null" -> missing-value test (unless that text is a real category in the column)
    if op in ("==", "!=") and _is_null_token(val):
        is_real_category = (
            val is not None
            and not pd.api.types.is_numeric_dtype(s)
            and str(val).strip().lower() in set(s.dropna().astype(str).str.lower().unique())
        )
        if not is_real_category:
            return s.isna() if op == "==" else s.notna()

    if op not in OPS:
        return None
    if pd.api.types.is_numeric_dtype(s):
        try:
            return OPS[op](s, float(val))
        except (TypeError, ValueError):
            return None
    if op in ("==", "!="):
        return OPS[op](s.astype(str).str.lower(), str(val).lower())
    return None


def apply_filters(df, filters):
    work = df
    for col, op, val in filters:
        mask = build_mask(work, col, val, op)
        if mask is None:
            raise IntentError(f"cannot apply filter: {col} {op} {val!r}")
        work = work[mask]
    return work


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _need(df, col, what):
    if col is None or col not in df.columns:
        raise IntentError(f"{what} is missing or not a column: {col!r}")
    return col


def _need_numeric(df, col, what):
    _need(df, col, what)
    if not pd.api.types.is_numeric_dtype(df[col]):
        raise IntentError(f"{what} {col!r} must be numeric for this operation (dtype: {df[col].dtype})")
    return col


def execute_intent(df: pd.DataFrame, intent: dict):
    """Returns (result, fig). Raises IntentError if the intent cannot be run faithfully."""
    op = intent.get("operation")
    if op in (None, "unsupported"):
        return None, None

    target = intent.get("target_column")
    group_cols = [c for c in _as_list(intent.get("group_by_column")) if c in df.columns]
    agg = intent.get("agg_func") or "mean"
    chart_type = intent.get("chart_type") or "none"
    if agg not in AGGS:
        raise IntentError(f"unsupported agg_func: {agg!r}")

    work = apply_filters(df, get_filters(intent))
    fig, result = None, None

    if op == "filter_count":
        return int(len(work)), None

    if len(work) == 0:
        raise IntentError("no rows match the filters")

    if op in ("aggregate", "filter_aggregate"):
        _need(df, target, "target_column")
        if agg in NUMERIC_AGGS:
            _need_numeric(df, target, "target_column")
        result = work[target].agg(agg)

    elif op == "value_counts":
        col = target if target in df.columns else (group_cols[0] if group_cols else None)
        _need(df, col, "target_column")
        result = work[col].value_counts()
        if chart_type == "bar":
            fig, ax = plt.subplots()
            result.plot(kind="bar", ax=ax)
            plt.xticks(rotation=45, ha="right")

    elif op == "groupby_agg":
        requested = _as_list(intent.get("group_by_column"))
        if not requested:
            raise IntentError("group_by_column missing")
        bad = [c for c in requested if c not in df.columns]
        if bad:
            raise IntentError(f"group_by_column not in data: {bad}")
        group_cols = requested
        if target in df.columns:
            if agg in NUMERIC_AGGS:
                _need_numeric(df, target, "target_column")
            result = work.groupby(group_cols)[target].agg(agg).sort_values(ascending=False)
            ylabel = f"{agg}({target})"
        elif agg == "count":
            result = work.groupby(group_cols).size().sort_values(ascending=False)
            ylabel = "count"
        else:
            raise IntentError(f"target_column missing or not a column: {target!r}")
        if chart_type in ("bar", "line"):
            fig, ax = plt.subplots()
            kind = "bar" if chart_type == "bar" else "line"
            (result.unstack(level=-1) if len(group_cols) > 1 else result).plot(kind=kind, ax=ax)
            ax.set_ylabel(ylabel)
            plt.xticks(rotation=45, ha="right")

    elif op == "top_n":
        _need_numeric(df, target, "target_column")
        n = int(intent.get("n") or 5)
        s = work[target].dropna()
        result = s.nsmallest(n) if intent.get("sort_order") == "asc" else s.nlargest(n)

    elif op == "correlation":
        second = intent.get("second_column")
        if second is None and isinstance(intent.get("group_by_column"), str):
            second = intent["group_by_column"]
        _need_numeric(df, target, "target_column")
        _need_numeric(df, second, "second_column")
        result = work[[target, second]].corr().iloc[0, 1]
        if chart_type == "scatter":
            fig, ax = plt.subplots()
            ax.scatter(work[second], work[target], alpha=0.5)
            ax.set_xlabel(second)
            ax.set_ylabel(target)

    elif op == "distribution":
        _need_numeric(df, target, "target_column")
        result = work[target].describe()
        if chart_type in ("hist", "none"):
            fig, ax = plt.subplots()
            work[target].hist(ax=ax, bins=20)
            ax.set_xlabel(target)

    else:
        raise IntentError(f"unknown operation: {op!r}")

    return result, fig


# ---------------- standalone statistical insights (no LLM) ----------------
def smart_insights(df: pd.DataFrame) -> list:
    insights = []
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        if n_outliers > 0:
            insights.append(f"**{col}**: {n_outliers} outlier(s) detected (IQR method).")
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr().abs()
        mask = pd.DataFrame(np.triu(np.ones(corr.shape), k=1).astype(bool),
                            index=corr.index, columns=corr.columns)
        pairs = corr.where(mask).stack()
        if len(pairs):
            max_pair, max_val = pairs.idxmax(), pairs.max()
            if max_val > 0.4:
                insights.append(f"**{max_pair[0]}** and **{max_pair[1]}** are correlated (r = {max_val:.2f}).")
    if not insights:
        insights.append("No strong outliers or correlations detected.")
    return insights
