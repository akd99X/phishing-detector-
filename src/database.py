import json
import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "phishing.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    source TEXT,
    text_preview TEXT,
    label INTEGER NOT NULL,
    probability REAL NOT NULL,
    is_phishing INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS features (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    features_json TEXT NOT NULL,
    FOREIGN KEY (analysis_id) REFERENCES analyses(id)
);

CREATE INDEX IF NOT EXISTS idx_analyses_phishing ON analyses(is_phishing);
"""


def get_connection(path=DB_PATH):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path=DB_PATH):
    conn = get_connection(path)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def save_analysis(raw_text, label, probability, features, source="cli", path=DB_PATH):
    conn = get_connection(path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO analyses (timestamp, source, text_preview, label, probability, is_phishing) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            datetime.utcnow().isoformat(),
            source,
            raw_text[:200],
            label,
            probability,
            int(label == 1),
        ),
    )
    analysis_id = cur.lastrowid
    cur.execute(
        "INSERT INTO features (analysis_id, features_json) VALUES (?, ?)",
        (analysis_id, json.dumps(features)),
    )
    conn.commit()
    conn.close()
    return analysis_id


def get_stats(path=DB_PATH):
    conn = get_connection(path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) AS total FROM analyses")
    total = cur.fetchone()["total"]
    cur.execute("SELECT COUNT(*) AS phish FROM analyses WHERE is_phishing = 1")
    phish = cur.fetchone()["phish"]
    conn.close()
    return {"total": total, "phishing": phish, "legitimate": total - phish}


def get_recent(limit=10, path=DB_PATH):
    conn = get_connection(path)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, timestamp, source, label, probability, is_phishing, text_preview "
        "FROM analyses ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_features(analysis_id, path=DB_PATH):
    conn = get_connection(path)
    cur = conn.cursor()
    cur.execute(
        "SELECT features_json FROM features WHERE analysis_id = ?", (analysis_id,)
    )
    row = cur.fetchone()
    conn.close()
    return json.loads(row["features_json"]) if row else None


def export_csv(output_path, path=DB_PATH):
    import csv

    rows = get_recent(limit=100000, path=path)
    if not rows:
        return 0
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    init_db()
    print(f"Database initialised at {DB_PATH}")