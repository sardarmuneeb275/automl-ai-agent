"""
app.py — Streamlit dashboard for the AutoML AI Agent.

Run it with:   streamlit run app.py
Then open the local URL Streamlit prints (usually http://localhost:8501).

Layout:
  Sidebar  -> dataset upload / sample picker, target column, controls
  Main     -> chat-style task box, Start/Pause/Resume/Stop, progress bar,
              live log terminal, results + charts, file explorer, history

Pause/Resume honesty note: execution advances one plan step per
Streamlit rerun, so Pause/Stop take effect BETWEEN steps. A step that
is already running (e.g. model training) finishes first. This is the
simple, understandable approach — no threads or complex frameworks.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from agent.executor import Executor
from agent.planner import parse_task
from utils import database, files

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="AutoML AI Agent", page_icon="🤖", layout="wide")

# --- Professional dark navy / green theme (matches the owner's brand) ---
st.markdown("""
<style>
  .stApp { background: linear-gradient(135deg, #081426 0%, #0b1e3a 60%, #0a2a3a 100%); }
  h1, h2, h3 { color: #ffffff !important; }
  .stMarkdown p, .stCaption { color: #cbd5e1; }
  section[data-testid="stSidebar"] { background: #0a1830; }
  .logbox { background:#020617; color:#4ade80; font-family:monospace;
            font-size:13px; padding:14px; border-radius:10px;
            border:1px solid #14532d; white-space:pre-wrap; max-height:320px;
            overflow-y:auto; }
  .stButton button { border-radius:10px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.title("🤖 AutoML AI Agent")
st.caption("Type a task in plain English — the agent plans it, runs it step by step, "
           "trains models, and saves a report. Intermediate-level, fully explainable.")

# ------------------------------------------------------------- session state
ss = st.session_state
ss.setdefault("df", None)
ss.setdefault("executor", None)
ss.setdefault("plan_steps", [])
ss.setdefault("step_index", 0)
ss.setdefault("running", False)
ss.setdefault("paused", False)
ss.setdefault("task_text", "")

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📂 Dataset")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON", type=["csv", "xlsx", "json"])
    samples = sorted(p.name for p in (ROOT / "data").glob("*.csv"))
    # Default to iris so a first-time visitor can press Start immediately.
    default_sample = samples.index("iris.csv") + 1 if "iris.csv" in samples else 0
    sample = st.selectbox("…or pick a sample dataset", ["(none)"] + samples,
                          index=default_sample)

    if uploaded is not None:
        tmp = files.ensure_outputs() / uploaded.name
        tmp.write_bytes(uploaded.getbuffer())
        ss.df = files.load_dataset(tmp)
    elif sample != "(none)":
        ss.df = files.load_dataset(ROOT / "data" / sample)

    target = None
    if ss.df is not None:
        st.success(f"Loaded: {ss.df.shape[0]} rows × {ss.df.shape[1]} columns")
        target = st.selectbox("Target column", list(ss.df.columns),
                              index=len(ss.df.columns) - 1)
        st.dataframe(ss.df.head(5), use_container_width=True)

    st.divider()
    st.header("🗂 Output files")
    out_files = files.list_output_files()
    if out_files:
        st.dataframe(pd.DataFrame(out_files), use_container_width=True, hide_index=True)
    else:
        st.caption("No outputs yet — run a task first.")

# ----------------------------------------------------------------- task input
st.subheader("💬 Give the agent a task")
examples = [
    "Analyze this dataset and build a classification model",
    "Do EDA and train a regression model with a report",
    "Cluster the customers into groups",
    "Train a neural network (deep learning) on this data",
]
task_text = st.text_input("Task", value=examples[0],
                          help="Try: " + " | ".join(examples))

col1, col2, col3, col4 = st.columns(4)
start = col1.button("▶ Start", type="primary", use_container_width=True)
pause = col2.button("⏸ Pause", use_container_width=True)
resume = col3.button("⏵ Resume", use_container_width=True)
stop = col4.button("⏹ Stop", use_container_width=True)

if start:
    plan = parse_task(task_text, has_dataset=ss.df is not None)
    if plan["blocked"]:
        st.error("⛔ " + plan["message"])
    elif ss.df is None:
        st.warning("Please upload a dataset or pick a sample first.")
    else:
        ss.executor = Executor(df=ss.df, target=target)
        ss.executor.log("🧠 " + plan["message"])
        ss.plan_steps = plan["steps"]
        ss.step_index = 0
        ss.running = True
        ss.paused = False
        ss.task_text = task_text
        ss.task_id = database.start_task(task_text)

if pause and ss.running:
    ss.paused = True
if resume and ss.running:
    ss.paused = False
if stop and ss.running:
    ss.running = False
    database.finish_task(ss.task_id, "stopped", "Stopped by user from dashboard.")
    if ss.executor:
        ss.executor.log("⏹ Task stopped by user.")

# ------------------------------------------------------- step-by-step engine
# One step per rerun keeps the UI responsive and makes Pause/Stop real.
if ss.running and not ss.paused:
    if ss.step_index < len(ss.plan_steps):
        step = ss.plan_steps[ss.step_index]
        ss.executor.log(f"▶ Step {ss.step_index + 1}/{len(ss.plan_steps)}: {step}")
        try:
            ss.executor.run_step(step)
            ss.step_index += 1
        except Exception as error:  # honest failure reporting
            ss.executor.log(f"❌ Step '{step}' failed: {error}")
            database.finish_task(ss.task_id, "failed", str(error))
            ss.running = False
        st.rerun()
    else:
        ss.running = False
        database.finish_task(ss.task_id, "completed",
                             f"Completed {len(ss.plan_steps)} steps.")
        ss.executor.log("✅ Task completed.")

# ------------------------------------------------------------------- display
if ss.plan_steps:
    done = ss.step_index
    st.progress(done / max(len(ss.plan_steps), 1),
                text=f"Progress: {done}/{len(ss.plan_steps)} steps"
                     + (" (paused)" if ss.paused else ""))

if ss.executor and ss.executor.logs:
    st.subheader("🖥 Execution log")
    st.markdown(f"<div class='logbox'>{'<br>'.join(ss.executor.logs)}</div>",
                unsafe_allow_html=True)

if ss.executor and ss.executor.results:
    st.subheader("📊 Results")
    for name, result in ss.executor.results.items():
        with st.expander(f"Result: {name}", expanded=True):
            if isinstance(result, dict) and "comparison" in result:
                st.dataframe(pd.DataFrame(result["comparison"]),
                             use_container_width=True, hide_index=True)
                st.success(f"Best model: {result['best_model']} — "
                           f"{result['best_metrics']}")
            st.json(result if isinstance(result, dict) else {"value": str(result)})
            if isinstance(result, dict):
                for chart in result.get("charts", []):
                    if Path(chart).exists():
                        st.image(chart, caption=Path(chart).name)

st.subheader("🕘 Task history")
history = database.list_tasks(10)
if history:
    st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
else:
    st.caption("No tasks yet.")
