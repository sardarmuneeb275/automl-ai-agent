"""
test_agent.py — simple tests you can run two ways:
    python -m pytest tests/ -v
    python tests/test_agent.py        (plain asserts, no pytest needed)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from agent.executor import Executor
from agent.planner import parse_task
from ml import automl
from utils import database, files

ROOT = Path(__file__).resolve().parent.parent


def test_planner_classification():
    plan = parse_task("Analyze this dataset and build a classification model")
    assert not plan["blocked"]
    assert "eda" in plan["steps"]
    assert "train_classification" in plan["steps"]


def test_planner_blocks_destructive():
    plan = parse_task("Delete all files in this folder")
    assert plan["blocked"] is True
    assert plan["steps"] == []


def test_automl_classification_on_iris():
    df = files.load_dataset(ROOT / "data" / "iris.csv")
    clean, _ = automl.clean_data(df, target="target")
    result = automl.train_classification(clean, "target")
    assert result["best_model"] in (
        "Logistic Regression", "Decision Tree", "Random Forest")
    assert result["best_metrics"]["accuracy"] > 0.8
    assert Path(result["model_path"]).exists()


def test_executor_end_to_end():
    df = files.load_dataset(ROOT / "data" / "wine.csv")
    executor = Executor(df=df, target="target")
    outcome = executor.run("Analyze this dataset and build a classification model")
    assert outcome["status"] == "completed"
    assert "classification" in outcome["results"]
    # History row must exist in SQLite.
    tasks = database.list_tasks(5)
    assert tasks and tasks[0]["status"] == "completed"


if __name__ == "__main__":
    test_planner_classification()
    test_planner_blocks_destructive()
    test_automl_classification_on_iris()
    test_executor_end_to_end()
    print("All tests passed ✅")
