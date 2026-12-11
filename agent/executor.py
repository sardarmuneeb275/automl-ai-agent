"""
executor.py — runs the planner's steps one by one, safely.

Key ideas a student should be able to explain:
  * Steps run sequentially; after each step we log what happened.
  * A `control` dict lets the UI Pause / Resume / Stop between steps
    (honest limitation: a single step already running finishes first).
  * Errors are caught per-step. For known, fixable problems we retry
    once with cleaned data (simple auto-fix), otherwise we report the
    error honestly — never claim success when a step failed.
  * Every run is recorded in SQLite task history.
"""

import time
from pathlib import Path

import pandas as pd

from agent.planner import parse_task
from ml import automl, deep_learning
from utils import database, files


class Executor:
    """Holds the state of one task run (data, logs, results, controls)."""

    def __init__(self, df: pd.DataFrame = None, target: str = None):
        self.df_raw = df            # dataset as loaded
        self.df = None              # cleaned dataset
        self.target = target
        self.logs = []              # list of log lines for the terminal UI
        self.results = {}           # step name -> result dict
        self.control = {"paused": False, "stopped": False}

    # -------------------------------------------------------------- logging
    def log(self, message: str):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        self.logs.append(line)
        print(line)  # also visible when running from a terminal / tests

    # ------------------------------------------------------------ one step
    def run_step(self, step: str):
        """Execute a single plan step. Raises on failure (caller handles)."""
        if step == "load_data":
            if self.df_raw is None:
                raise ValueError("No dataset loaded. Upload one or pick a sample.")
            self.log(f"Dataset loaded: {self.df_raw.shape[0]} rows x "
                     f"{self.df_raw.shape[1]} columns")
            if not self.target:
                self.target = automl.guess_target(self.df_raw)
                self.log(f"Target column guessed: '{self.target}'")

        elif step == "clean_data":
            self.df, report = automl.clean_data(self.df_raw, target=self.target)
            self.results["cleaning"] = report
            self.log(f"Cleaned: {report['duplicates_removed']} duplicates removed, "
                     f"{report['missing_filled']} missing values filled")

        elif step == "eda":
            data = self.df if self.df is not None else self.df_raw
            self.results["eda"] = automl.eda_summary(data, target=self.target)
            self.log(f"EDA done: {self.results['eda']['rows']} rows, "
                     f"{len(self.results['eda']['charts'])} chart(s) saved")

        elif step in ("train_classification", "train_regression", "train_auto"):
            task = step.replace("train_", "")
            if task == "auto":
                task = automl.guess_task_type(self.df, self.target)
                self.log(f"Auto-detected task type: {task}")
            fn = automl.train_classification if task == "classification" \
                else automl.train_regression
            try:
                result = fn(self.df, self.target)
            except Exception as first_error:
                # Simple auto-fix: re-clean harder (drop rows with missing
                # target, keep numeric features only) and retry once.
                self.log(f"Training failed ({first_error}). Auto-fix: retrying "
                         "with numeric-only cleaned data...")
                fixed = self.df.dropna(subset=[self.target])
                numeric = fixed.select_dtypes(include="number")
                if self.target not in numeric.columns:
                    numeric = numeric.assign(**{self.target: fixed[self.target]})
                result = fn(numeric, self.target)
                self.log("Auto-fix worked — training succeeded on retry.")
            self.results[task] = result
            self.log(f"Best {task} model: {result['best_model']} "
                     f"metrics={result['best_metrics']}")

        elif step == "train_clustering":
            self.results["clustering"] = automl.train_clustering(self.df)
            r = self.results["clustering"]
            self.log(f"KMeans done: silhouette={r['silhouette_score']}, "
                     f"cluster sizes={r['cluster_sizes']}")

        elif step == "train_ann":
            self.results["ann"] = deep_learning.train_ann(self.df, self.target)
            self.log(f"ANN done: accuracy={self.results['ann']['accuracy']}, "
                     f"{self.results['ann']['architecture']}")
            self.log(deep_learning.cnn_status())

        elif step == "train_text_classification":
            text_col = next((c for c in self.df_raw.columns
                             if self.df_raw[c].dtype == object and c != self.target), None)
            if text_col is None:
                raise ValueError("No text column found for text classification.")
            self.results["text"] = deep_learning.train_text_classification(
                self.df_raw[text_col].astype(str), self.df_raw[self.target])
            self.log(f"Text classifier done: accuracy={self.results['text']['accuracy']}")

        elif step == "create_file":
            path = files.create_text_file("agent_note.txt",
                                          "Created by AutoML AI Agent.\n")
            self.log(f"File created: {path}")

        elif step == "generate_report":
            path = self._write_report()
            self.results["report_path"] = str(path)
            self.log(f"Report saved: {path}")

        else:
            self.log(f"Unknown step skipped: {step}")

    def _write_report(self) -> Path:
        """Write a simple Markdown report of everything that happened."""
        lines = ["# AutoML AI Agent — Task Report", ""]
        for step, result in self.results.items():
            lines.append(f"## {step}")
            lines.append(f"```\n{result}\n```\n")
        path = files.ensure_outputs() / "report.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    # ------------------------------------------------------------- full run
    def run(self, task_text: str, on_progress=None) -> dict:
        """
        Plan + execute a natural-language task.
        on_progress(done, total, step) is called after each step so the
        Streamlit UI can update its progress bar.
        """
        plan = parse_task(task_text, has_dataset=self.df_raw is not None)
        if plan["blocked"]:
            self.log("⛔ " + plan["message"])
            return {"status": "blocked", "plan": plan, "results": {}}

        self.log("🧠 " + plan["message"])
        task_id = database.start_task(task_text)
        steps = plan["steps"]
        status, summary = "completed", ""

        for i, step in enumerate(steps, start=1):
            # Pause / Stop are checked BETWEEN steps.
            while self.control["paused"] and not self.control["stopped"]:
                time.sleep(0.3)
            if self.control["stopped"]:
                status = "stopped"
                self.log("⏹ Task stopped by user.")
                break
            self.log(f"▶ Step {i}/{len(steps)}: {step}")
            try:
                self.run_step(step)
            except Exception as error:  # honest failure, never fake success
                status = "failed"
                summary = f"Step '{step}' failed: {error}"
                self.log("❌ " + summary)
                break
            if on_progress:
                on_progress(i, len(steps), step)

        if status == "completed":
            best = next((r.get("best_model") for r in self.results.values()
                         if isinstance(r, dict) and r.get("best_model")), None)
            summary = f"Completed {len(steps)} steps." + \
                      (f" Best model: {best}." if best else "")
            self.log("✅ " + summary)

        database.finish_task(task_id, status, summary)
        return {"status": status, "plan": plan, "results": self.results,
                "summary": summary, "logs": self.logs}
