# tweet-noise-filter

A 5.7 MB 4-bit transformer + metadata MLP noise filter for social feeds, running inside a 53 KB C binary with no Python, PyTorch, or ONNX runtime.

Built to replace the cloud LLM noise-filter step in [x-zen](https://github.com/tejush1998/x-zen) (X Zen) on an 8 GB Apple M2 MacBook Air. Peak memory footprint is about 13–14 MB during an 85-tweet batch, and 0 MB when idle because the binary runs per batch and exits.

## Quick start

```bash
make
make demo
```

On macOS, `make` compiles `noise_filter.c` with `clang -O3 -framework Accelerate -lz`. On Linux, it builds with `-lm -lz` (zero BLAS dependency), or pass `make USE_OPENBLAS=1` to link OpenBLAS.

Sample output from `make demo` (10 synthetic rows in `examples/sample_tweets.tsv`, threshold `0.55`):

```text
id	score	noise	form	electra_score
1	0.9537	1	social	0.9404
2	0.7819	1	opinion	0.7466
3	0.0692	0	data	0.0705
4	0.0868	0	launch	0.0881
5	0.9126	1	social	0.9079
6	0.1087	0	data	0.0964
7	0.9326	1	social	0.9338
8	0.9109	1	social	0.9154
9	0.1343	0	how_to	0.1012
10	0.9245	1	social	0.7903
```

Row `8` is engagement bait that mentions "three big labs" and "2027" (`0.9109`, noise). Row `3` is a benchmark writeup (`0.0692`, keep), row `4` is a Rust runtime launch (`0.0868`, keep), row `9` is a CVE note (`0.1343`, keep), and row `10` is Chinese promo spam (`0.9245`, noise).

## Measured numbers

Tested on an Apple M2 (8 GB RAM).

- **Binary size:** 53 KB (`noise-filter`)
- **Model file:** 5.68 MB gzipped (`models/noise_filter.nfbin`, 7.10 MB raw)
- **Memory (85-tweet batch, cold start to exit):** 12.75 MB peak memory footprint, 16.58 MB max RSS on `examples/sample_tweets.tsv` repeated to 85 rows; 13.77 MB footprint / 17.58 MB max RSS on an 85-tweet real feed batch
- **Idle memory:** 0 MB (spawns per batch and exits)
- **Latency:** 0.56 s cold start on 85 short sample rows; ~1.4 s per 85 real tweets (13.69 s total across 823 held-out tweets, including gunzip and load)

### C vs PyTorch parity

Measured across 823 unseen calibration tweets with `scripts/check_parity.py`:

| Output | PyTorch AUC | C AUC | Median abs diff | Mean abs diff |
|---|---:|---:|---:|---:|
| ELECTRA-Q4 | 0.8954 | 0.8960 | 0.000026 | 0.001513 |
| Fused (ELECTRA + MLP) | 0.9229 | 0.9228 | 0.000024 | 0.001205 |

The small tail differences (`max_diff` ~0.13 on fused) come from the simplified C WordPiece tokenizer (it does not implement full Unicode accent stripping).

## How we got here (ablation)

All versions were trained on the same strict time split of 8,041 LLM-labeled tweets (`z-ai/glm-5.3-flash`, 35.1% noise, ~31 noisy tweets per 85-tweet batch). First 79 batches trained (71 train + 8 calibration for V11), last 18 batches (1,490 tweets) held out for test.

| Version | Approach | Compressed size | ROC-AUC | Noise caught at ≥90% prec | Noise caught at ≥85% prec |
|---|---|---:|---:|---|---|
| V1 | Flat TF-IDF + LogisticRegression | 168 KB | 0.8557 | 7.4 / 31 | 11.7 / 31 |
| V5 | Hashed multi-task Q4 (zero vocab) | 91.7 KB | 0.9060 | 14.5 / 31 | 18.3 / 31 |
| V6 | Chi2-pruned 6K TF-IDF Q4 + GBDT/MLP | 86.7 KB | 0.9072 | 14.2 / 31 | 20.5 / 31 |
| V8-MINI | Folded-Q4 `potion-base-8M` + 6K TF-IDF + LGBM/MLP | 320 KB | 0.9179 | 17.4 / 31 | 21.7 / 31 |
| V11 | Q4 `ELECTRA-Small-13M` + metadata MLP | 4.8 MB* | 0.9197 | 16.9 / 31 | 21.7 / 31 |

\* The V11 benchmark fused Q4 `ELECTRA-Small-13M` with the 320 KB `V8-MINI` model (4.8 MB total with vocabulary pruned to train-active tokens). To keep the C runner small and dependency-free, the standalone `train.py` and exported `models/noise_filter.nfbin` replace `V8-MINI` with a 2-layer metadata MLP and keep all 30,522 standard WordPiece tokens (5.68 MB gzipped), scoring `0.9228` AUC on the latest 10-batch calibration split.

### Why bag-of-words hit a wall

Static embeddings and TF-IDF mix a tweet's words together. That made engagement bait dressed in tech brand names (for example, a post about getting rich with friends from big AI labs) look like tech news, and made hype-bait containing words like "open-source" or "AI agent" slip past. Switching to 12-layer self-attention (`google/electra-small-discriminator`, 13.5M parameters) let the model read sentence tone and rhetoric rather than just keywords.

On the latest held-out 85-tweet batch (33 labeled noise by GLM), V11 matched 29 of 33 noisy tweets while letting 52 of 59 real product launches through across all 18 test batches (88.1% at `t=0.55`, 93.2% at `t=0.67`).

## What is inside `models/noise_filter.nfbin`

Custom binary format (`NFB1`, gzipped):

1. Header (`NFB1`, 10 `uint32` dims, default threshold `float32`)
2. Standard 30,522-token WordPiece vocabulary from `google/electra-small-discriminator` (no scraped usernames or tweet text)
3. Per-row symmetric 4-bit quantized (`q` in `-7..+7`, 99.9% outlier clip) embeddings and 12 encoder layers, with `token_type_embeddings[0]` pre-added into `position_embeddings`
4. FP32 LayerNorms, biases, and multi-task heads (`noise`, 7-class `form`, `relevant`, `junk_topic`)
5. FP32 scaler and 2-layer metadata fusion MLP (34 inputs -> 32 -> 16 -> 1) blended with the ELECTRA logit

### Memory optimization

The first version of `noise_filter.c` inflated the whole 7.1 MB model into a temporary buffer before parsing it and called `malloc` once per vocab token, peaking at 21.4 MB. Streaming directly from `gzread()` with a 64 KB buffer and packing the vocabulary into one flat arena dropped peak memory footprint to 12.8–13.8 MB.

## Input / output protocol

Stdin expects one tab-separated row per tweet (12 fields; escape `\`, `\t`, `\n` inside text):

```text
tweet_id	words	media_count	has_links	promoted	likes	retweets	replies	views	author_noise_rate	author_seen	escaped_text
```

Stdout writes one tab-separated row per tweet:

```text
tweet_id	score	noise	form	electra_score
```

Pass an optional threshold as the second argument (`./noise-filter models/noise_filter.nfbin 0.65`). Lower values block more aggressively; higher values are more conservative.

## Retrain on your own feed

The bundled model was trained on one reader's English-heavy tech/AI feed labels. To train your own from a SQLite database with the X Zen schema (`tweets`, `tweet_topics`, `topics`):

```bash
# Train and export production model (calibrates metadata MLP on the latest 10 batches)
uv run --with torch --with transformers --with scikit-learn --with numpy \
  python3 train.py --db path/to/feed.db --mode prod --out models/noise_filter.nfbin \
  --save-eval-npz parity.npz

# Verify C vs PyTorch parity
uv run --with numpy --with scikit-learn \
  python3 scripts/check_parity.py --db path/to/feed.db --npz parity.npz
```

To benchmark on a strict held-out split (last 18 batches untouched), pass `--mode eval`.

## Limitations

- Trained on one person's `glm-5.3-flash` labels (mostly English AI and software tweets). It will miss topics or tastes it was never shown.
- Chinese (`zh`) accuracy relies mostly on the metadata MLP and bait cues because only ~10% of the training tweets were Chinese.
- Short 1-line product launches without technical details can still look like shoutouts or promos.
- The bundled `noise_filter.c` uses one reusable dequantization buffer for simplicity and targets macOS Accelerate by default; Linux without OpenBLAS uses a plain C matmul loop and runs slower.

## Credits

- Base backbone: [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator)
- Tiny local-inference inspiration: [`mesm-tts`](https://huggingface.co/mesmertech/mesm-tts) and [`webxtract`](https://github.com/taehnkim/webxtract)

## License

MIT
