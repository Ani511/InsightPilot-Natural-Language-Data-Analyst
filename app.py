"""
InsightPilot - Natural-Language Data Analyst (Streamlit UI).
Engine lives in core.py. Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st
from groq import Groq

from core import IntentError, execute_intent, get_intent, profile_dataset, smart_insights

st.set_page_config(page_title="InsightPilot")
st.title("InsightPilot: Natural-Language Data Analyst")
st.caption("Upload a CSV, ask questions in plain English, get real pandas-computed answers.")

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Groq API Key", type="password",
                            help="Free key: https://console.groq.com/keys")
    model_name = st.selectbox("Model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])

if "df" not in st.session_state:
    st.session_state.df = None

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

            try:
                result, fig = execute_intent(df, intent)
            except IntentError as e:
                result, fig = None, None
                st.error(f"Could not run this analysis faithfully: {e}")
            else:
                if result is not None:
                    st.write("**Result:**")
                    if isinstance(result, (pd.Series, pd.DataFrame)):
                        st.dataframe(result)
                    else:
                        st.write(result)
                elif intent.get("operation") == "unsupported":
                    st.warning("This question can't be answered with the supported analyses on this dataset.")
                if fig is not None:
                    st.pyplot(fig)
