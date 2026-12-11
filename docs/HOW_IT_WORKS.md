# How It Works — Simple Explanation

## The big idea in one line
You type a sentence → the **planner** turns it into a to-do list → the
**executor** does each item using the **ML/DL modules** → the **dashboard**
shows progress, logs, charts and results, and everything is saved in
`outputs/` + SQLite history.

## Module by module

### `app.py` — the dashboard (Streamlit)
The only file you run. Sidebar = dataset upload/sample picker + output file
explorer. Main area = task box, Start/Pause/Resume/Stop, progress bar, log
terminal, results, charts, task history.
*Key trick:* the app runs **one plan step per rerun**, so Pause/Stop really
work (between steps) without threads or complex frameworks.

### `agent/planner.py` — the brain (simple version)
Keyword matching: "analyze" → EDA step, "classification" → train
classification, "cluster" → KMeans, etc. Destructive words (delete, wipe)
are blocked. No API key needed. Later you can replace `parse_task()` with an
LLM call — nothing else changes because everything else only uses the plan.

### `agent/executor.py` — the worker
Runs steps in order, logs each one, catches errors. If training fails, it
retries once with harder-cleaned numeric-only data (simple auto-fix). If it
still fails, it reports the failure honestly and marks the task `failed` in
history — it never pretends success.

### `ml/automl.py` — machine learning engine
- `clean_data`: duplicates out, median/mode filling, label encoding, scaling.
- `eda_summary`: shape, missing values, target distribution + 2 charts.
- `train_classification`: Logistic Regression vs Decision Tree vs Random
  Forest → accuracy/precision/recall/F1 (+ROC-AUC if binary) → best model
  tuned a little with GridSearchCV → saved with joblib + confusion matrix.
- `train_regression`: Linear vs Random Forest → RMSE/MAE/R².
- `train_clustering`: KMeans + silhouette score + cluster chart.

### `ml/deep_learning.py` — deep learning, laptop-friendly
- ANN = scikit-learn `MLPClassifier` (a real neural network: input → hidden
  layer of 64 neurons → output). No GPU/TensorFlow needed.
- Text/sentiment = TF-IDF + Logistic Regression (classic NLP baseline).
- CNN = optional TensorFlow path; if TF isn't installed you get a clear
  message instead of a crash.

### `utils/files.py` and `utils/database.py`
Files: load CSV/Excel/JSON, extract PDF text if `pypdf` exists, create
files/folders safely inside `outputs/`. Database: SQLite task history
(task, status, start/finish time, summary) in `outputs/history.db`.

## Workflow example
Task: *"Analyze this dataset and build a classification model"* (iris.csv)
1. Planner → `[load_data, clean_data, eda, train_classification, generate_report]`
2. Executor loads 150 rows, cleans, makes EDA charts
3. Trains 3 classifiers, compares metrics, saves the best model
4. Writes `outputs/report.md`; history row saved in SQLite

## Interview talking points (2 minutes)
- "I built an intermediate-level AutoML agent: a rule-based planner converts
  natural-language tasks into steps, an executor runs them with logging,
  error handling and an auto-fix retry, and scikit-learn modules do
  cleaning, EDA, model comparison and selection."
- "I chose MLP for the ANN so deep learning runs on any laptop without
  TensorFlow; CNN is an optional guarded path."
- "Safety: destructive commands are refused, writes stay inside outputs/,
  failures are reported honestly, and every run is logged in SQLite."
- "Next steps I'd add: an LLM planner via API, FastAPI serving, Docker."

## Verified results (from actually running it)
- Iris classification: all three models 0.9333 accuracy; Logistic
  Regression selected as best (first on tied F1).
- Diabetes regression: Linear Regression best, R² 0.4526, RMSE 53.85.
- Wine clustering: KMeans k=3, silhouette 0.2849.
- Wine ANN (MLP): accuracy 1.0 on the held-out split.
- Reviews sentiment (TF-IDF + LR): accuracy 1.0 on the small sample set.
- Tests: 4 passed. Streamlit dashboard served HTTP 200 headlessly.
