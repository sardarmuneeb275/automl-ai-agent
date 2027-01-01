# 🤖 AutoML AI Agent — Autonomous Machine Learning, Deep Learning & Automation System

A personal AI automation assistant that runs on your own laptop. Type a task in
plain English, click **Start**, and watch the agent plan the work, clean the
data, run EDA, train and compare ML/DL models, save the best model, and write
a report — step by step, with a live log.

Built at **intermediate level** for a BS Data Science student: simple clean
architecture, commented code, free/open-source tools only, professional
dark dashboard. No API key required.

### 🚀 [Try the live demo](https://automl-ai-agent-muneeb.streamlit.app)

No installation needed — the iris sample dataset is preloaded, just press
**Start** and watch the agent plan, train, and report.

![Dashboard preview](dashboard-preview.png)
*UI preview image (illustration of the dashboard layout).*

## ✨ Features
- **Chat-style task input** with Start / Pause / Resume / Stop controls
- **Live progress bar + execution log terminal**
- **Rule-based planner**: breaks your sentence into subtasks (no LLM needed;
  optional LLM hook documented via `.env.example`)
- **ML automation**: cleaning, EDA + charts, classification
  (Logistic Regression / Decision Tree / Random Forest), regression
  (Linear / Random Forest), clustering (KMeans + silhouette), small
  GridSearchCV tuning, model comparison, best-model saving with joblib
- **Deep Learning**: ANN (scikit-learn MLP neural network), text
  classification / sentiment (TF-IDF + Logistic Regression), optional
  TensorFlow CNN path (guarded — clear message if TF is not installed)
- **File automation**: CSV / Excel / JSON loading, PDF text extraction
  (optional pypdf), create files/folders inside `outputs/`
- **Safety**: destructive tasks (delete/wipe) are refused; errors are
  reported honestly; simple auto-fix retry with cleaned data
- **Task history** in SQLite; results, charts and reports in the dashboard

## 🏗 Architecture
```
You type a task
      │
      ▼
agent/planner.py    keywords -> list of steps (the plan)
      │
      ▼
agent/executor.py   runs steps one by one, logs, catches errors,
      │             auto-fix retry, Pause/Stop between steps
      ├──► ml/automl.py          cleaning, EDA, ML models
      ├──► ml/deep_learning.py   ANN, text classification, optional CNN
      ├──► utils/files.py        datasets, outputs workspace
      └──► utils/database.py     SQLite task history
      │
      ▼
app.py (Streamlit)  dashboard: controls, progress, logs, results, history
```

## 📁 Project structure
```
automl-ai-agent/
├── app.py                  # Streamlit dashboard (run this)
├── agent/
│   ├── planner.py          # natural language -> plan
│   └── executor.py         # runs the plan safely, step by step
├── ml/
│   ├── automl.py           # cleaning, EDA, classification/regression/clustering
│   └── deep_learning.py    # ANN, text classification, optional CNN
├── utils/
│   ├── files.py            # CSV/Excel/JSON/PDF + outputs workspace
│   └── database.py         # SQLite task history
├── data/                   # sample datasets: iris, wine, diabetes, reviews
├── tests/test_agent.py     # tests (pytest or plain python)
├── docs/HOW_IT_WORKS.md    # module-by-module explanation + interview points
├── screenshots/            # dashboard preview
├── outputs/                # models, charts, reports, history.db (runtime)
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Install & run on Windows 11
Open **PowerShell** or **Command Prompt** and run exactly:

```powershell
cd path\to\automl-ai-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).
To stop the app press `Ctrl + C` in the terminal.

> Don't have Python? Install Python 3.11+ from python.org and tick
> **"Add python.exe to PATH"** during setup.

Run the tests:
```powershell
python tests\test_agent.py
```

## 💬 Example tasks to type
Pick a sample dataset in the sidebar first (e.g. `iris.csv`, target `target`), then try:
- `Analyze this dataset and build a classification model`
- `Do EDA and train a regression model with a report` (use `diabetes.csv`)
- `Cluster the customers into groups` (use `wine.csv`)
- `Train a neural network (deep learning) on this data`
- `Do sentiment text classification` (use `reviews.csv`, target `sentiment`)

## ⚠️ Honest limitations
- The planner is **rule-based** (keyword matching), not a full LLM agent.
  It understands the supported task types above, not arbitrary requests.
  An LLM can be plugged into `agent/planner.py` later via `.env`.
- **Pause/Stop act between steps** — a step already running finishes first.
- TensorFlow/CNN is optional and not in `requirements.txt`
  (`pip install tensorflow` to enable).
- It only writes inside the project's `outputs/` folder, by design.

## 🛣 Expand later
LLM planner via API key • FastAPI model serving • Docker • more models
(XGBoost) • scheduled automation • voice input.

See [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) for a simple explanation of
every module and interview talking points.
