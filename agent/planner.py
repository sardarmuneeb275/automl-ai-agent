"""
planner.py — the "brain" that turns a sentence into a plan.

How it works (simple on purpose):
    The user types a task in plain English, e.g.
    "Analyze this dataset and build a classification model".
    This module looks for keywords (analyze, classify, cluster, ...)
    and returns a list of small steps. The executor then runs those
    steps one by one.

No LLM / API key is required. If you later add an API key in .env,
you can replace `parse_task` with an LLM call — the rest of the
project does not need to change, because it only uses the plan list.
"""

import re

# Words that signal each kind of task. Keeping them in one place makes
# the planner easy to extend: just add a word to the right list.
KEYWORDS = {
    "eda": ["analyze", "analyse", "eda", "explore", "summary", "describe", "insights"],
    "classification": ["classify", "classification", "predict category", "churn", "spam"],
    "regression": ["regression", "predict price", "predict value", "forecast value", "predict amount"],
    "clustering": ["cluster", "clustering", "segment", "group customers", "kmeans", "k-means"],
    "deep_learning": ["deep learning", "neural network", "ann", "cnn", "image classification"],
    "text_classification": ["text classification", "sentiment", "nlp", "classify text", "classify reviews"],
    "report": ["report", "dashboard", "charts", "visualize", "visualise", "graphs"],
    "create_file": ["create file", "make file", "create folder", "make folder", "new folder"],
    "train_model": ["train", "build a model", "build model", "machine learning model", "ml model"],
}

# Words that mean something destructive. The agent refuses these and
# asks the user to do them manually (safety rule from the brief).
DESTRUCTIVE_WORDS = ["delete", "remove all", "format", "wipe", "drop table", "rm -", "erase"]


def detect_intents(text: str) -> list:
    """Return the list of task types found in the user's sentence."""
    text = text.lower()
    found = []
    for intent, words in KEYWORDS.items():
        if any(word in text for word in words):
            found.append(intent)
    return found


def is_destructive(text: str) -> bool:
    """True if the task asks for something destructive (delete, wipe...)."""
    text = text.lower()
    return any(word in text for word in DESTRUCTIVE_WORDS)


def parse_task(text: str, has_dataset: bool = True) -> dict:
    """
    Turn a natural-language task into an execution plan.

    Returns a dict like:
        {
          "task": original text,
          "intents": ["eda", "classification"],
          "steps": ["load_data", "clean_data", "eda", "train_classification", ...],
          "blocked": False,          # True for destructive tasks
          "message": "human readable explanation",
        }
    """
    if is_destructive(text):
        return {
            "task": text,
            "intents": [],
            "steps": [],
            "blocked": True,
            "message": "This looks destructive (delete/wipe). For safety the agent "
                       "will not run it. Please do it manually if you really mean it.",
        }

    intents = detect_intents(text)

    # "train a model" without saying which kind -> we decide later from
    # the target column (few categories = classification, else regression).
    steps = []
    if has_dataset:
        steps += ["load_data", "clean_data"]

    if "eda" in intents or not intents:
        steps.append("eda")

    if "classification" in intents:
        steps.append("train_classification")
    if "regression" in intents:
        steps.append("train_regression")
    if "clustering" in intents:
        steps.append("train_clustering")
    if "deep_learning" in intents:
        steps.append("train_ann")
    if "text_classification" in intents:
        steps.append("train_text_classification")

    # Generic "build a model" with no specific type -> auto-detect.
    if "train_model" in intents and not any(
        s.startswith("train_") for s in steps
    ):
        steps.append("train_auto")

    if "create_file" in intents:
        steps.append("create_file")

    # Almost every data task ends with a report the user can read.
    if has_dataset and ("report" in intents or len(steps) > 2):
        steps.append("generate_report")

    # Remove duplicates but keep the original order.
    steps = list(dict.fromkeys(steps))

    return {
        "task": text,
        "intents": intents,
        "steps": steps,
        "blocked": False,
        "message": f"Plan created with {len(steps)} step(s): {', '.join(steps)}",
    }
