"""
database.py — saves task history in a small SQLite database.

SQLite is built into Python, needs no server, and stores everything
in one file (outputs/history.db). Perfect for a student project.
"""

import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "outputs" / "history.db"


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task TEXT,
            status TEXT,
            started TEXT,
            finished TEXT,
            summary TEXT
        )
        """
    )
    return conn


def start_task(task_text: str) -> int:
    """Insert a new task row with status 'running'. Returns its id."""
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO tasks (task, status, started) VALUES (?, 'running', ?)",
        (task_text, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    task_id = cur.lastrowid
    conn.close()
    return task_id


def finish_task(task_id: int, status: str, summary: str) -> None:
    """Mark a task as completed / failed / stopped with a short summary."""
    conn = _connect()
    conn.execute(
        "UPDATE tasks SET status=?, finished=?, summary=? WHERE id=?",
        (status, datetime.now().isoformat(timespec="seconds"), summary, task_id),
    )
    conn.commit()
    conn.close()


def list_tasks(limit: int = 20) -> list:
    """Return the most recent tasks as a list of dicts (newest first)."""
    conn = _connect()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
