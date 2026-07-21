"""SQLite persistence for generated pairs, model predictions, and metrics."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, kind TEXT NOT NULL, model TEXT, params_json TEXT NOT NULL,
  started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS pairs (
  pair_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
  source_text TEXT NOT NULL, target_text TEXT NOT NULL, source_lang TEXT NOT NULL,
  target_lang TEXT NOT NULL, source_type TEXT NOT NULL, prompt TEXT,
  retrieval_json TEXT, status TEXT NOT NULL, error TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS predictions (
  prediction_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
  pair_id TEXT NOT NULL REFERENCES pairs(pair_id), model TEXT NOT NULL,
  prediction_text TEXT NOT NULL, metadata_json TEXT,
  UNIQUE(run_id, pair_id)
);
CREATE TABLE IF NOT EXISTS metrics (
  run_id TEXT NOT NULL REFERENCES runs(run_id), name TEXT NOT NULL, value REAL NOT NULL,
  PRIMARY KEY(run_id, name)
);
"""


@contextmanager
def connect(path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(SCHEMA)
        yield connection
        connection.commit()
    finally:
        connection.close()


def start_run(connection: sqlite3.Connection, run_id: str, kind: str, model: str, params: dict[str, Any]) -> None:
    connection.execute("INSERT INTO runs(run_id, kind, model, params_json) VALUES (?, ?, ?, ?)", (run_id, kind, model, json.dumps(params, ensure_ascii=False)))


def save_pair(connection: sqlite3.Connection, pair: dict[str, Any]) -> None:
    connection.execute(
        """INSERT OR REPLACE INTO pairs(pair_id, run_id, source_text, target_text, source_lang, target_lang, source_type, prompt, retrieval_json, status, error)
        VALUES (:pair_id, :run_id, :source_text, :target_text, :source_lang, :target_lang, :source_type, :prompt, :retrieval_json, :status, :error)""",
        pair,
    )


def save_prediction(connection: sqlite3.Connection, run_id: str, pair_id: str, model: str, text: str, metadata: dict[str, Any]) -> None:
    connection.execute("INSERT OR REPLACE INTO predictions(run_id, pair_id, model, prediction_text, metadata_json) VALUES (?, ?, ?, ?, ?)", (run_id, pair_id, model, text, json.dumps(metadata, ensure_ascii=False)))


def save_metrics(connection: sqlite3.Connection, run_id: str, values: dict[str, float]) -> None:
    connection.executemany("INSERT OR REPLACE INTO metrics(run_id, name, value) VALUES (?, ?, ?)", [(run_id, key, value) for key, value in values.items()])
