#!/usr/bin/env python3
"""
Verify numerical parity between the C runner (./noise-filter) and PyTorch
reference predictions saved by train.py --save-eval-npz.

Usage:
  uv run --with numpy --with scikit-learn \
    python3 scripts/check_parity.py --db path/to/feed.db --model models/noise_filter.nfbin --npz parity.npz
"""

import argparse
import json
import re
import sqlite3
import subprocess
import time
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

URL_REGEX = re.compile(r"https?://\S+")


def escape_tsv(text):
    return (
        (text or "")
        .replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", " ")
    )


def load_rows(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT
            tw.id, tw.text, tw.author_username, tw.batch,
            tw.like_count, tw.retweet_count, tw.reply_count, tw.view_count,
            tw.links, tw.media, tw.promoted, MAX(tt.noise) AS noise
        FROM tweets tw
        JOIN tweet_topics tt ON tw.id = tt.tweet_id
        GROUP BY tw.id
        ORDER BY tw.batch ASC, tw.fetched_at ASC, tw.id ASC
        """
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def build_tsv(eval_rows, train_rows):
    prior = float(np.mean([int(r["noise"]) for r in train_rows]))
    counts = defaultdict(lambda: [0, 0])
    for row in train_rows:
        author = (row["author_username"] or "").lower()
        counts[author][0] += int(row["noise"])
        counts[author][1] += 1

    lines = []
    for row in eval_rows:
        author = (row["author_username"] or "").lower()
        if author in counts:
            rate = (counts[author][0] + 3.5 * prior) / (counts[author][1] + 3.5)
            seen = float(counts[author][1])
        else:
            rate = prior
            seen = 0.0
        words = len(URL_REGEX.sub("", row["text"] or "").split())
        try:
            media_count = len(json.loads(row["media"] or "[]"))
        except Exception:
            media_count = 1 if len(row["media"] or "") > 2 else 0
        has_links = 1 if (row["links"] and len(row["links"]) > 2) else 0
        promoted = 1 if (row["promoted"] or 0) > 0 else 0
        lines.append(
            f"{row['id']}\t{words}\t{media_count}\t{has_links}\t{promoted}\t"
            f"{row['like_count'] or 0}\t{row['retweet_count'] or 0}\t"
            f"{row['reply_count'] or 0}\t{row['view_count'] or 0}\t"
            f"{rate:.6f}\t{seen:.1f}\t{escape_tsv(row['text'])}"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--binary", default="./noise-filter")
    parser.add_argument("--model", default="models/noise_filter.nfbin")
    parser.add_argument("--npz", required=True)
    parser.add_argument("--calib-batches", type=int, default=10)
    args = parser.parse_args()

    rows = load_rows(args.db)
    batches = sorted(set(r["batch"] for r in rows if r["batch"]))
    val_start = max(1, len(batches) - args.calib_batches)
    train_rows = [r for r in rows if r["batch"] in set(batches[:val_start])]
    eval_rows = [r for r in rows if r["batch"] in set(batches[val_start:])]

    tsv_payload = build_tsv(eval_rows, train_rows)
    start = time.perf_counter()
    proc = subprocess.run(
        [args.binary, args.model],
        input=tsv_payload,
        text=True,
        capture_output=True,
        check=True,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    c_final, c_electra = [], []
    for line in proc.stdout.strip().splitlines():
        parts = line.split("\t")
        c_final.append(float(parts[1]))
        c_electra.append(float(parts[4]))
    c_final = np.array(c_final)
    c_electra = np.array(c_electra)

    ref = np.load(args.npz)
    py_en = ref["va_en"] if "va_en" in ref else ref["te_en"]
    py_final = ref["va_final"] if "va_final" in ref else ref["te_final"]
    y_true = ref["y_va"] if "y_va" in ref else ref["y_te"]

    diff_en = np.abs(c_electra - py_en)
    diff_final = np.abs(c_final - py_final)

    print(f"Parity check on {len(eval_rows)} tweets ({elapsed_ms:.1f} ms total):")
    print(
        f"  ELECTRA-Q4 | PyTorch AUC={roc_auc_score(y_true, py_en):.4f} "
        f"C AUC={roc_auc_score(y_true, c_electra):.4f} | "
        f"median_diff={np.median(diff_en):.6f} mean_diff={diff_en.mean():.6f} max_diff={diff_en.max():.6f}"
    )
    print(
        f"  FUSED      | PyTorch AUC={roc_auc_score(y_true, py_final):.4f} "
        f"C AUC={roc_auc_score(y_true, c_final):.4f} | "
        f"median_diff={np.median(diff_final):.6f} mean_diff={diff_final.mean():.6f} max_diff={diff_final.max():.6f}"
    )


if __name__ == "__main__":
    main()
