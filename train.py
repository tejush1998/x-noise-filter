#!/usr/bin/env python3
"""
Train and export a Q4-quantized ELECTRA-Small + metadata MLP noise filter (NFB1).

Reads labeled tweets from a SQLite database (tables: tweets, tweet_topics, topics)
matching the X Zen / x-nitter schema.

Usage:
  # Evaluate on a strict time split (first N-26 train, next 8 calib, last 18 test):
  uv run --with torch --with transformers --with scikit-learn --with numpy \
    python3 train.py --db path/to/feed.db --mode eval --out models/noise_filter_eval.nfbin

  # Train production model (first N-10 train, latest 10 calibrate):
  uv run --with torch --with transformers --with scikit-learn --with numpy \
    python3 train.py --db path/to/feed.db --mode prod --out models/noise_filter.nfbin
"""

import argparse
import gzip
import json
import math
import os
import re
import sqlite3
import struct
import time
import warnings
from collections import defaultdict

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

MODEL_NAME = "google/electra-small-discriminator"
FORM_NAMES = ["social", "opinion", "news", "launch", "how_to", "data", "mechanism"]
FORM_TO_INDEX = {name: idx for idx, name in enumerate(FORM_NAMES)}

URL_REGEX = re.compile(r"https?://\S+")

ZH_BAIT_SUBSTRINGS = [
    "全网", "白嫖", "羊毛", "收藏", "爆料", "放水", "福利", "抽奖",
    "限新用户", "扫码", "领取", "哈哈", "笑死", "🚨",
]

HIRING_SUBSTRINGS = ["we're hiring", "is hiring", "join our team", "open roles"]
CODE_SUBSTRINGS = ["```", "github.com", "=>", "def ", "import "]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_cached_electra_paths():
    """Find cached config dir and safetensors path under ~/.cache/huggingface/hub."""
    hub_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/models--google--electra-small-discriminator/snapshots"
    )
    cfg_dir = None
    safetensors_path = None
    if os.path.isdir(hub_dir):
        for snap in sorted(os.listdir(hub_dir)):
            full_dir = os.path.join(hub_dir, snap)
            if not os.path.isdir(full_dir):
                continue
            has_cfg = os.path.isfile(os.path.join(full_dir, "config.json"))
            has_vocab = os.path.isfile(os.path.join(full_dir, "vocab.txt"))
            if has_cfg and has_vocab:
                cfg_dir = full_dir
            sf_candidate = os.path.join(full_dir, "model.safetensors")
            if os.path.isfile(sf_candidate):
                safetensors_path = sf_candidate
    return cfg_dir, safetensors_path


def load_tweets_from_db(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT
            tw.id,
            tw.text,
            tw.author_username,
            tw.batch,
            tw.like_count,
            tw.retweet_count,
            tw.reply_count,
            tw.view_count,
            tw.links,
            tw.media,
            tw.promoted,
            tw.liked,
            tw.lang,
            tw.form,
            tw.relevant,
            MAX(tt.noise) AS noise,
            AVG(tt.confidence) AS confidence,
            GROUP_CONCAT(t.name, '|') AS topic_names
        FROM tweets tw
        JOIN tweet_topics tt ON tw.id = tt.tweet_id
        JOIN topics t ON t.id = tt.topic_id
        GROUP BY tw.id
        ORDER BY tw.batch ASC, tw.fetched_at ASC, tw.id ASC
        """
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def count_media(media_raw):
    if not media_raw or len(media_raw) <= 2:
        return 0
    try:
        parsed = json.loads(media_raw)
        if isinstance(parsed, list):
            return len(parsed)
    except Exception:
        pass
    return 1


def count_clean_words(text):
    clean = URL_REGEX.sub("", text or "")
    return len(clean.split())


def format_electra_text(row):
    raw_text = (row["text"] or "").strip()
    word_count = count_clean_words(raw_text)
    media_count = count_media(row["media"])
    clean_text = URL_REGEX.sub("[URL]", raw_text)
    return f"[{word_count}w|m{media_count}] {clean_text}"


def logit_scalar(prob):
    clipped = max(1e-5, min(1.0 - 1e-5, float(prob)))
    return math.log(clipped / (1.0 - clipped))


def logit_array(probs):
    clipped = np.clip(probs, 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


def sigmoid_array(logits):
    clipped = np.clip(logits, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def build_author_stats(rows, prior):
    counts = defaultdict(lambda: [0, 0])
    for row in rows:
        author = (row["author_username"] or "").lower()
        counts[author][0] += int(row["noise"])
        counts[author][1] += 1
    return counts, prior


def lookup_author_stats(author_username, author_counts, prior):
    author = (author_username or "").lower()
    if author in author_counts:
        noise_sum, seen_count = author_counts[author]
        smoothed_rate = (noise_sum + 3.5 * prior) / (seen_count + 3.5)
        return smoothed_rate, float(seen_count)
    return prior, 0.0


def extract_meta_features_batch(
    rows, electra_noise, electra_form, electra_rel, electra_junk, author_counts, prior
):
    """Exact mirror of extract_meta_features() in noise_filter.c."""
    feature_rows = []
    for idx, row in enumerate(rows):
        text = row["text"] or ""
        words = count_clean_words(text)
        media_count = count_media(row["media"])
        has_links = 1 if (row["links"] and len(row["links"]) > 2) else 0
        promoted = 1 if (row["promoted"] or 0) > 0 else 0

        likes = float(row["like_count"] or 0)
        retweets = float(row["retweet_count"] or 0)
        replies = float(row["reply_count"] or 0)
        views = float(row["view_count"] or 0)

        author_rate, author_seen = lookup_author_stats(
            row["author_username"], author_counts, prior
        )

        n_chars = len(text.encode("utf-8"))
        n_lines = text.count("\n") + 1
        n_excl = text.count("!") + text.count("！")
        n_quest = text.count("?") + text.count("？")
        n_colon = text.count(":") + text.count("：")
        n_upper = sum(1 for ch in text if "A" <= ch <= "Z")
        n_alpha = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        n_cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        n_emoji = sum(1 for ch in text if 0x1F300 <= ord(ch) <= 0x1FAFF)

        upper_ratio = float(n_upper) / float(n_alpha if n_alpha > 0 else 1)
        is_zh = 1.0 if n_cjk >= 5 else 0.0
        zh_bait = float(sum(1 for sub in ZH_BAIT_SUBSTRINGS if sub in text))

        text_lower = text.lower()
        is_hiring = 1.0 if any(sub in text_lower for sub in HIRING_SUBSTRINGS) else 0.0
        has_code = 1.0 if any(sub in text for sub in CODE_SUBSTRINGS) else 0.0

        vec = [
            logit_scalar(electra_noise[idx]),
            float(electra_form[idx, 0]),
            float(electra_form[idx, 1]),
            float(electra_form[idx, 2]),
            float(electra_form[idx, 3]),
            float(electra_form[idx, 4]),
            float(electra_form[idx, 5]),
            float(electra_form[idx, 6]),
            logit_scalar(electra_rel[idx]),
            logit_scalar(electra_junk[idx]),
            math.log1p(max(0, n_chars)),
            math.log1p(max(0, words)),
            math.log1p(n_lines),
            float(words <= 10),
            float(words >= 45),
            float(media_count),
            float(has_links > 0),
            float(promoted > 0),
            math.log1p(max(0.0, likes)),
            math.log1p(max(0.0, retweets)),
            math.log1p(max(0.0, replies)),
            math.log1p(max(0.0, views)),
            retweets / (likes + 10.0),
            replies / (likes + 10.0),
            likes / (views + 100.0),
            author_rate,
            math.log1p(max(0.0, author_seen)),
            is_zh,
            zh_bait,
            float(n_emoji),
            float(n_excl),
            float(n_quest),
            float(n_colon),
            upper_ratio + 0.5 * is_hiring - 0.3 * has_code,
        ]
        feature_rows.append(vec)
    return np.array(feature_rows, dtype=np.float32)


class TweetDataset(Dataset):
    def __init__(self, texts, y_noise, y_form, y_rel, y_junk, sample_weights, tokenizer, max_len=128):
        self.enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.y_noise = torch.tensor(y_noise, dtype=torch.float32)
        self.y_form = torch.tensor(y_form, dtype=torch.long)
        self.y_rel = torch.tensor(y_rel, dtype=torch.float32)
        self.y_junk = torch.tensor(y_junk, dtype=torch.float32)
        self.sample_weights = torch.tensor(sample_weights, dtype=torch.float32)

    def __len__(self):
        return len(self.y_noise)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "y_noise": self.y_noise[idx],
            "y_form": self.y_form[idx],
            "y_rel": self.y_rel[idx],
            "y_junk": self.y_junk[idx],
            "sample_weight": self.sample_weights[idx],
        }


class MultiTaskElectra(nn.Module):
    def __init__(self, cfg_dir, safetensors_path):
        super().__init__()
        if cfg_dir and safetensors_path:
            cfg = AutoConfig.from_pretrained(cfg_dir, local_files_only=True)
            self.encoder = AutoModel.from_config(cfg)
            state = load_safetensors(safetensors_path)
            enc_keys = set(self.encoder.state_dict().keys())
            cleaned = {}
            for key, tensor in state.items():
                if key in enc_keys:
                    cleaned[key] = tensor
                elif key.startswith("electra.") and key[len("electra."):] in enc_keys:
                    cleaned[key[len("electra."):]] = tensor
            self.encoder.load_state_dict(cleaned, strict=True)
        else:
            self.encoder = AutoModel.from_pretrained(MODEL_NAME, use_safetensors=True)

        hidden_dim = self.encoder.config.hidden_size
        self.pool_norm = nn.LayerNorm(hidden_dim * 2, eps=1e-12)
        self.dropout = nn.Dropout(0.15)
        self.head_noise = nn.Linear(hidden_dim * 2, 1)
        self.head_form = nn.Linear(hidden_dim * 2, 7)
        self.head_rel = nn.Linear(hidden_dim * 2, 1)
        self.head_junk = nn.Linear(hidden_dim * 2, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden_seq = outputs.last_hidden_state
        cls_vec = hidden_seq[:, 0, :]
        mask_f = attention_mask.unsqueeze(-1).float()
        mean_vec = (hidden_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        pooled = self.dropout(self.pool_norm(torch.cat([cls_vec, mean_vec], dim=-1)))
        return (
            self.head_noise(pooled).squeeze(-1),
            self.head_form(pooled),
            self.head_rel(pooled).squeeze(-1),
            self.head_junk(pooled).squeeze(-1),
        )


@torch.no_grad()
def predict_electra(model, loader, device):
    model.eval()
    noise_list, form_list, rel_list, junk_list = [], [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        ln, lf, lr_out, lj = model(ids, mask)
        noise_list.append(torch.sigmoid(ln).cpu().numpy())
        form_list.append(torch.softmax(lf, dim=-1).cpu().numpy())
        rel_list.append(torch.sigmoid(lr_out).cpu().numpy())
        junk_list.append(torch.sigmoid(lj).cpu().numpy())
    return (
        np.concatenate(noise_list),
        np.vstack(form_list),
        np.concatenate(rel_list),
        np.concatenate(junk_list),
    )


def quantize_q4_per_row(weight_tensor, use_max=False):
    """Per-row symmetric 4-bit quantization (q in [-7..+7]) -> (scales, packed_bytes, dequant_f32)."""
    weights = weight_tensor.detach().cpu().numpy().astype(np.float32)
    if use_max:
        clip_val = np.max(np.abs(weights), axis=-1, keepdims=True) + 1e-12
    else:
        clip_val = np.percentile(np.abs(weights), 99.9, axis=-1, keepdims=True) + 1e-12
    scales = (clip_val / 7.0).astype(np.float32)
    q_int = np.clip(np.round(np.clip(weights, -clip_val, clip_val) / scales), -7, 7).astype(np.int8)
    dequant = (q_int.astype(np.float32) * scales).astype(np.float32)

    flat = (q_int.ravel() + 8).astype(np.uint8)
    if len(flat) % 2 == 1:
        flat = np.append(flat, 8)
    packed = ((flat[0::2] << 4) | (flat[1::2] & 0x0F)).tobytes()
    return scales.ravel().astype(np.float32), packed, dequant


def apply_q4_inplace(model):
    """Replace 2D Q4-exported weights with their exact dequantized values before MLP calibration."""
    enc = model.encoder
    targets = [
        enc.embeddings.word_embeddings.weight,
        enc.embeddings_project.weight,
    ]
    for layer in enc.encoder.layer:
        targets.extend([
            layer.attention.self.query.weight,
            layer.attention.self.key.weight,
            layer.attention.self.value.weight,
            layer.attention.output.dense.weight,
            layer.intermediate.dense.weight,
            layer.output.dense.weight,
        ])
    for param in targets:
        _, _, dequant = quantize_q4_per_row(param, use_max=False)
        param.data.copy_(torch.from_numpy(dequant).to(param.device))


def export_nfb1(out_path, model, tokenizer, scaler, mlp, blend_weight_electra, default_threshold, max_seq_len=128):
    """Serialize Q4 ELECTRA-Small + standard WordPiece vocab + metadata MLP into gzipped NFB1 binary."""
    enc = model.encoder
    cfg = enc.config
    vocab_size = cfg.vocab_size
    emb_dim = cfg.embedding_size
    hidden_dim = cfg.hidden_size
    num_layers = cfg.num_hidden_layers
    num_heads = cfg.num_attention_heads
    inter_dim = cfg.intermediate_size

    meta_input_dim = len(scaler.mean_)
    meta_hidden1 = mlp.coefs_[0].shape[1]
    meta_hidden2 = mlp.coefs_[1].shape[1]

    buf = bytearray()
    buf.extend(b"NFB1")
    buf.extend(
        struct.pack(
            "<10If",
            vocab_size,
            emb_dim,
            hidden_dim,
            num_layers,
            num_heads,
            inter_dim,
            max_seq_len,
            meta_input_dim,
            meta_hidden1,
            meta_hidden2,
            float(default_threshold),
        )
    )

    id_to_tok = {idx: tok for tok, idx in tokenizer.get_vocab().items()}
    for token_id in range(vocab_size):
        token_bytes = id_to_tok.get(token_id, "[UNK]").encode("utf-8")
        buf.extend(struct.pack("<H", len(token_bytes)))
        buf.extend(token_bytes)

    def write_f32(tensor_or_arr):
        if isinstance(tensor_or_arr, torch.Tensor):
            arr = tensor_or_arr.detach().cpu().numpy().astype("<f4")
        else:
            arr = np.asarray(tensor_or_arr, dtype="<f4")
        buf.extend(arr.tobytes())

    def write_q4(tensor):
        # Weights were already Q4-quantized in place; use exact row max to avoid double-clipping.
        scales, packed, _ = quantize_q4_per_row(tensor, use_max=True)
        buf.extend(scales.astype("<f4").tobytes())
        buf.extend(packed)

    # Pre-add token_type_embeddings[0] into position_embeddings.
    write_q4(enc.embeddings.word_embeddings.weight)
    pos_emb = enc.embeddings.position_embeddings.weight[:max_seq_len].detach().cpu().numpy()
    tok_type0 = enc.embeddings.token_type_embeddings.weight[0].detach().cpu().numpy()
    write_f32(pos_emb + tok_type0[None, :])
    write_f32(enc.embeddings.LayerNorm.weight)
    write_f32(enc.embeddings.LayerNorm.bias)
    write_q4(enc.embeddings_project.weight)
    write_f32(enc.embeddings_project.bias)

    for layer in enc.encoder.layer:
        write_q4(layer.attention.self.query.weight)
        write_f32(layer.attention.self.query.bias)
        write_q4(layer.attention.self.key.weight)
        write_f32(layer.attention.self.key.bias)
        write_q4(layer.attention.self.value.weight)
        write_f32(layer.attention.self.value.bias)
        write_q4(layer.attention.output.dense.weight)
        write_f32(layer.attention.output.dense.bias)
        write_f32(layer.attention.output.LayerNorm.weight)
        write_f32(layer.attention.output.LayerNorm.bias)

        write_q4(layer.intermediate.dense.weight)
        write_f32(layer.intermediate.dense.bias)
        write_q4(layer.output.dense.weight)
        write_f32(layer.output.dense.bias)
        write_f32(layer.output.LayerNorm.weight)
        write_f32(layer.output.LayerNorm.bias)

    write_f32(model.pool_norm.weight)
    write_f32(model.pool_norm.bias)
    write_f32(model.head_noise.weight)
    write_f32(model.head_noise.bias)
    write_f32(model.head_form.weight)
    write_f32(model.head_form.bias)
    write_f32(model.head_rel.weight)
    write_f32(model.head_rel.bias)
    write_f32(model.head_junk.weight)
    write_f32(model.head_junk.bias)

    # Transpose sklearn coefs to [out_dim, in_dim] row-major for C.
    write_f32(scaler.mean_)
    write_f32(scaler.scale_)
    write_f32(mlp.coefs_[0].T)
    write_f32(mlp.intercepts_[0])
    write_f32(mlp.coefs_[1].T)
    write_f32(mlp.intercepts_[1])
    write_f32(mlp.coefs_[2].T.ravel())
    write_f32(mlp.intercepts_[2])
    write_f32(np.array([blend_weight_electra], dtype=np.float32))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as out_file:
        out_file.write(bytes(buf))

    gz_size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    raw_size_mb = len(buf) / (1024.0 * 1024.0)
    print(f"Exported {out_path}: {gz_size_mb:.2f} MB gzipped ({raw_size_mb:.2f} MB raw)", flush=True)


def prepare_labels(rows, batch_order, total_train_batches):
    y_noise = np.array([int(row["noise"]) for row in rows], dtype=np.int32)
    y_form = np.array([FORM_TO_INDEX.get(row["form"], -1) for row in rows], dtype=np.int32)
    y_rel = np.array(
        [int(row["relevant"]) if row["relevant"] is not None else -1 for row in rows],
        dtype=np.int32,
    )
    y_junk = np.array(
        [
            1
            if (
                "personal ramblings" in (row["topic_names"] or "").lower()
                or "other" in (row["topic_names"] or "").lower().split("|")
            )
            else 0
            for row in rows
        ],
        dtype=np.int32,
    )
    conf = np.array([float(row["confidence"] or 0.75) for row in rows], dtype=np.float32)
    recency = np.array(
        [0.65 + 0.70 * (batch_order[row["batch"]] / max(1, total_train_batches - 1)) for row in rows],
        dtype=np.float32,
    )
    return y_noise, y_form, y_rel, y_junk, conf * recency


def main():
    parser = argparse.ArgumentParser(
        description="Train and export a Q4 ELECTRA-Small + metadata MLP noise filter (NFB1)"
    )
    parser.add_argument("--db", default="feed.db", help="Path to SQLite DB (X Zen schema)")
    parser.add_argument("--mode", choices=["eval", "prod"], default="prod")
    parser.add_argument("--out", default="models/noise_filter.nfbin")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--save-eval-npz", default="")
    args = parser.parse_args()

    device = get_device()
    cfg_dir, safetensors_path = resolve_cached_electra_paths()
    tokenizer = AutoTokenizer.from_pretrained(cfg_dir or MODEL_NAME, local_files_only=bool(cfg_dir))

    rows = load_tweets_from_db(args.db)
    batches = sorted(set(row["batch"] for row in rows if row["batch"]))

    if args.mode == "eval":
        test_start = max(1, len(batches) - 18)
        val_start = max(1, test_start - 8)
        train_batches = set(batches[:val_start])
        val_batches = set(batches[val_start:test_start])
        test_batches = set(batches[test_start:])
        batch_order = {b: i for i, b in enumerate(batches[:val_start])}
    else:
        val_start = max(1, len(batches) - 10)
        train_batches = set(batches[:val_start])
        val_batches = set(batches[val_start:])
        test_batches = set()
        batch_order = {b: i for i, b in enumerate(batches[:val_start])}

    train_rows = [row for row in rows if row["batch"] in train_batches]
    val_rows = [row for row in rows if row["batch"] in val_batches]
    test_rows = [row for row in rows if row["batch"] in test_batches]

    print(
        f"Mode={args.mode} | Device={device} | Train={len(train_rows)} ({len(train_batches)}b) | "
        f"CalibVal={len(val_rows)} ({len(val_batches)}b) | Test={len(test_rows)} ({len(test_batches)}b)",
        flush=True,
    )

    y_tr, yf_tr, yr_tr, yj_tr, sw_tr = prepare_labels(train_rows, batch_order, len(train_batches))
    y_va = np.array([int(row["noise"]) for row in val_rows], dtype=np.int32)
    y_te = np.array([int(row["noise"]) for row in test_rows], dtype=np.int32)

    tr_texts = [format_electra_text(row) for row in train_rows]
    va_texts = [format_electra_text(row) for row in val_rows]
    te_texts = [format_electra_text(row) for row in test_rows]

    ds_tr = TweetDataset(tr_texts, y_tr, yf_tr, yr_tr, yj_tr, sw_tr, tokenizer, max_len=128)
    ds_va = TweetDataset(
        va_texts,
        y_va,
        np.full(len(val_rows), -1),
        np.full(len(val_rows), -1),
        np.zeros(len(val_rows)),
        np.ones(len(val_rows)),
        tokenizer,
        max_len=128,
    )

    dl_tr = DataLoader(ds_tr, batch_size=16, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=32, shuffle=False)

    torch.manual_seed(42)
    model = MultiTaskElectra(cfg_dir, safetensors_path).to(device)

    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    opt_params = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.02,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    grad_accum = 2
    optimizer = torch.optim.AdamW(opt_params, lr=6.5e-5)
    total_steps = (len(dl_tr) // grad_accum + 1) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")
    ce_form = nn.CrossEntropyLoss(ignore_index=-1)

    best_va_auc = -1.0
    best_state = None
    start_time = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        for step_idx, batch in enumerate(dl_tr):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            yn = batch["y_noise"].to(device)
            yf = batch["y_form"].to(device)
            yr = batch["y_rel"].to(device)
            yj = batch["y_junk"].to(device)
            sw = batch["sample_weight"].to(device)

            ln, lf, lr_out, lj = model(ids, mask)
            yn_smooth = yn * 0.94 + 0.03
            loss_n = (bce_none(ln, yn_smooth) * sw).mean()
            loss_f = ce_form(lf, yf) if (yf >= 0).any() else 0.0
            rel_mask = yr >= 0
            loss_r = bce_none(lr_out[rel_mask], yr[rel_mask]).mean() if rel_mask.any() else 0.0
            loss_j = bce_none(lj, yj).mean()

            loss = (loss_n + 0.35 * loss_f + 0.15 * loss_r + 0.25 * loss_j) / grad_accum
            loss.backward()
            total_loss += loss.item() * grad_accum

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        va_p, _, _, _ = predict_electra(model, dl_va, device)
        va_auc = roc_auc_score(y_va, va_p)
        print(
            f"  Epoch {epoch + 1}/{args.epochs} | loss={total_loss / len(dl_tr):.4f} | "
            f"val_AUC={va_auc:.4f} | {time.perf_counter() - start_time:.1f}s",
            flush=True,
        )
        if va_auc > best_va_auc:
            best_va_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)

    apply_q4_inplace(model)
    va_en, va_ef, va_er, va_ej = predict_electra(model, dl_va, device)
    print(f"  Post-Q4 CalibVal ELECTRA AUC: {roc_auc_score(y_va, va_en):.4f}", flush=True)

    prior = float(y_tr.mean())
    author_counts, _ = build_author_stats(train_rows, prior)
    X_va_meta = extract_meta_features_batch(
        val_rows, va_en, va_ef, va_er, va_ej, author_counts, prior
    )

    scaler = StandardScaler()
    X_va_scaled = scaler.fit_transform(X_va_meta)
    mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=2.5,
        max_iter=400,
        random_state=42,
    )
    mlp.fit(X_va_scaled, y_va)
    blend_weight_electra = 0.55

    export_nfb1(
        args.out, model, tokenizer, scaler, mlp, blend_weight_electra, args.threshold, max_seq_len=128
    )

    if len(test_rows) == 0 and args.save_eval_npz:
        va_mlp_p = mlp.predict_proba(X_va_scaled)[:, 1]
        va_final = sigmoid_array(
            blend_weight_electra * logit_array(va_en) + (1.0 - blend_weight_electra) * logit_array(va_mlp_p)
        )
        print(f"  Prod CalibVal Fused AUC={roc_auc_score(y_va, va_final):.4f}", flush=True)
        np.savez(
            args.save_eval_npz,
            va_en=va_en,
            va_final=va_final,
            y_va=y_va,
            va_ids=np.array([row["id"] for row in val_rows]),
        )

    if len(test_rows) > 0:
        ds_te = TweetDataset(
            te_texts,
            y_te,
            np.full(len(test_rows), -1),
            np.full(len(test_rows), -1),
            np.zeros(len(test_rows)),
            np.ones(len(test_rows)),
            tokenizer,
            max_len=128,
        )
        dl_te = DataLoader(ds_te, batch_size=32, shuffle=False)
        te_en, te_ef, te_er, te_ej = predict_electra(model, dl_te, device)
        X_te_meta = extract_meta_features_batch(
            test_rows, te_en, te_ef, te_er, te_ej, author_counts, prior
        )
        te_mlp_p = mlp.predict_proba(scaler.transform(X_te_meta))[:, 1]
        te_final = sigmoid_array(
            blend_weight_electra * logit_array(te_en) + (1.0 - blend_weight_electra) * logit_array(te_mlp_p)
        )

        auc_e = roc_auc_score(y_te, te_en)
        auc_f = roc_auc_score(y_te, te_final)
        prec, rec, thresh = precision_recall_curve(y_te, te_final)
        f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
        best_i = int(np.argmax(f1s))
        print(
            f"\n[EVAL TEST SET {len(test_rows)} tweets] ELECTRA-Q4 AUC={auc_e:.4f} -> Fused AUC={auc_f:.4f} | "
            f"Max-F1={f1s[best_i]:.4f} | Acc={accuracy_score(y_te, (te_final >= thresh[best_i]).astype(int)) * 100:.2f}%",
            flush=True,
        )
        noise_85 = 85.0 * y_te.mean()
        for target_p in (0.90, 0.85, 0.80):
            valid = np.where(prec[:-1] >= target_p)[0]
            if len(valid) > 0:
                idx = valid[np.argmax(rec[valid])]
                p_val, r_val, t_val = prec[idx], rec[idx], thresh[idx]
                killed = noise_85 * r_val
                fk = killed / max(p_val, 1e-9) - killed
                print(f"  P>={int(target_p * 100)}% (t={t_val:.2f}): kills {killed:.1f}/{noise_85:.1f} | FK={fk:.1f}/85", flush=True)

        if args.save_eval_npz:
            np.savez(args.save_eval_npz, te_en=te_en, te_final=te_final, y_te=y_te)


if __name__ == "__main__":
    main()
