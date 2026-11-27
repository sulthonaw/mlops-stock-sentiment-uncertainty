#!/bin/sh
set -e

mkdir -p /mlflow/mlruns

# Seed persistent volume on first run and normalize Windows artifact paths
if [ ! -f /mlflow/mlruns.db ] && [ -f /seed/mlruns.db ]; then
  echo "[mlflow-init] Seeding /mlflow/mlruns.db and /mlflow/mlruns from host..."
  cp /seed/mlruns.db /mlflow/mlruns.db
  if [ -d /seed/mlruns ]; then
    cp -r /seed/mlruns/. /mlflow/mlruns/
  fi

  python - <<'PY'
import sqlite3

db_path = "/mlflow/mlruns.db"
conn = sqlite3.connect(db_path)
cur = conn.cursor()

tables = [
    r[0]
    for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
]

for table in tables:
    cols = cur.execute(f'PRAGMA table_info("{table}")').fetchall()
    text_cols = [c[1] for c in cols if "CHAR" in (c[2] or "").upper() or "TEXT" in (c[2] or "").upper() or c[2] == ""]
    for col in text_cols:
        cur.execute(
            f'UPDATE "{table}" SET "{col}" = REPLACE("{col}", ?, ?) WHERE "{col}" LIKE ?',
            ("file:E:/mlops-stock-sentiment-uncertainty/mlruns", "file:///mlflow/mlruns", "%E:/mlops-stock-sentiment-uncertainty/mlruns%"),
        )
        cur.execute(
            f'UPDATE "{table}" SET "{col}" = REPLACE("{col}", ?, ?) WHERE "{col}" LIKE ?',
            ("E:/mlops-stock-sentiment-uncertainty/mlruns", "/mlflow/mlruns", "%E:/mlops-stock-sentiment-uncertainty/mlruns%"),
        )

conn.commit()
conn.close()
print("[mlflow-init] Normalized artifact paths in /mlflow/mlruns.db")
PY
fi

exec mlflow server \
  --backend-store-uri sqlite:////mlflow/mlruns.db \
  --default-artifact-root /mlflow/mlruns \
  --host 0.0.0.0 \
  --port 5000
