# tweet-noise-filter

A tiny local filter that keeps ads, engagement bait, memes, and empty chatter out of an X feed, running offline on a laptop with zero cloud calls.

Built to run on an 8 GB MacBook Air. On a typical 85-tweet batch, it drops roughly 30 noisy posts and passes the remaining ~55 through cleanly. It is a 5.7 MB 4-bit model inside a 53 KB C binary, using ~13–14 MB of RAM while scoring and 0 MB when idle.

## What it filters out

Trained to match an LLM reader's rule: *keep facts, mechanics, comparisons, data, reasoning, and concrete takeaways; drop everything else.*

**Blocked as noise:**

- **Banter and reactions:** `"holy fuck [link]"`, `"LMAO that launch got dunked so hard. wild times"`
- **Engagement bait:** `"good morning builders! what are you shipping this weekend?"`, `"the only way to grow on x is to connect more. if you are into tech or AI say hi"`
- **Hype stories dressed in tech keywords:** `"if you want to make filthy money in 2027, forget startups. had dinner with friends at three big labs and learned one secret"`
- **Chinese promo and coupon spam:** `"全网疯了！先收藏再看，半年会员全白嫖，扫码免费领取🚨🔥"`
- **Vague personal takes and shoutouts** without a concrete reason or takeaway

**Let through:**

- **Benchmarks and data:** `"we benchmarked SQLite WAL vs Postgres for 10k req/s writes. p99 latency dropped from 42ms to 4.1ms because we removed one lock around the writer thread."`
- **Tool and product launches with substance:** `"releasing ren v0.1: a stateful agent runtime written in Rust. each agent runs in its own isolated snapshot with deterministic replay."` (In testing across 75 real launches, it let 52 of 59 good products through at `t=0.55`, and 55 of 59 at `t=0.67`.)
- **How-tos, writeups, and security notes:** `"CVE writeup: a missing bounds check in the header parser lets any unauthenticated client crash the worker process before TLS auth runs."`
- **Mechanism explainers:** posts explaining how or why something works, even in plain casual prose

**Where it still misses:**

- Ultra-short one-line product launches with no description of what the tool does (they look like shoutouts)
- Legit tools written like clickbait (e.g. ALL CAPS + `"SAVE THIS"`)
- Subtle off-topic research written in a serious analytical tone
- Some Chinese (`zh`) posts, since only ~10% of the training data was Chinese

## Quick start

```bash
make
make demo
```

Output on the 10 synthetic demo posts in `examples/sample_tweets.tsv` (threshold `0.55`, where `1` = noise and `0` = keep):

```text
id	score	noise	form	electra_score
1	0.9537	1	social	0.9404   # profanity + link reaction
2	0.7819	1	opinion	0.7466   # "grow on x ... say hi"
3	0.0692	0	data	0.0705   # SQLite WAL benchmark
4	0.0868	0	launch	0.0881   # Rust agent runtime launch
5	0.9126	1	social	0.9079   # "LMAO ... wild times"
6	0.1087	0	data	0.0964   # Q4 packing explanation
7	0.9326	1	social	0.9338   # "good morning builders!"
8	0.9109	1	social	0.9154   # "filthy money ... three big labs" bait
9	0.1343	0	how_to	0.1012   # CVE writeup
10	0.9245	1	social	0.7903   # Chinese coupon spam
```

Pass a custom threshold to tune how aggressive it is:

```bash
./noise-filter models/noise_filter.nfbin 0.65   # gentler, fewer false drops
./noise-filter models/noise_filter.nfbin 0.50   # stricter
```

## Real-feed accuracy

Trained on 8,041 tweets labeled by `z-ai/glm-5.3-flash` (~35% noise, ~31 noisy tweets per 85-tweet batch). First 79 batches trained (71 train + 8 calibration for V11); latest 18 batches (1,490 tweets) held out for testing.

| Version | What it used | Size | ROC-AUC | ≥90% prec | ≥85% prec | ≥80% prec (default) |
|---|---|---:|---:|---|---|---|
| V1 | TF-IDF + LogisticRegression | 168 KB | 0.8557 | 7.4 / 31 | 11.7 / 31 | 15.9 / 31 |
| V6 | Pruned 6K TF-IDF Q4 + GBDT/MLP | 86.7 KB | 0.9072 | 14.2 / 31 | 20.5 / 31 | 22.9 / 31 |
| V8-MINI | Folded-Q4 `potion-base-8M` + TF-IDF + LGBM/MLP | 320 KB | 0.9179 | 17.4 / 31 | 21.7 / 31 | 23.1 / 31 |
| V11 | Q4 `ELECTRA-Small-13M` + `V8-MINI` | 4.8 MB* | 0.9194 | 17.2 / 31 | 22.0 / 31 | **24.6 / 31** |

At the default threshold (`t=0.55`, ~80% precision), V11 averages **24.6 / 31** noisy tweets caught per 85 tweets across all 18 held-out batches (~6 borderline drops per batch). On the latest held-out 85-tweet batch (where GLM dropped 33 posts), it caught **29 / 33** while dropping 8 borderline posts GLM kept.

\* The bundled `models/noise_filter.nfbin` replaces `V8-MINI` with a small 2-layer metadata MLP and keeps all 30,522 standard WordPiece tokens (5.68 MB gzipped) so the C binary stays dependency-free (`0.9228` AUC on the latest 10-batch calibration split).

Keyword-based models (V1–V8) kept getting fooled by engagement bait packed with tech words like "open-source", "AI agent", or "DeepMind". Moving to a small 12-layer self-attention model (`google/electra-small-discriminator`) solved that by reading tone and sentence structure.

## Footprint and parity

Measured on an Apple M2 (8 GB RAM):

- **Binary:** 53 KB (`noise-filter`), no Python, PyTorch, or ONNX runtime
- **Model:** 5.68 MB gzipped (`models/noise_filter.nfbin`, standard WordPiece vocab only, no scraped handles or tweets)
- **Peak memory:** 12.75 MB footprint (16.58 MB max RSS) on 85 short rows; 13.77 MB footprint (17.58 MB max RSS) on 85 real tweets; **0 MB idle**
- **Latency:** 0.56 s on 85 short rows; ~1.4 s per 85 real tweets (13.69 s across 823 tweets, including gunzip and load)
- **Build:** `clang -O3 -framework Accelerate -lz` on macOS; plain `-lm -lz` on Linux (or `make USE_OPENBLAS=1`)
- **C vs PyTorch parity** (823 unseen tweets): `0.9229` PyTorch AUC vs `0.9228` C AUC (median abs diff `0.000024`)

## Retrain on your own feed

The bundled weights reflect one reader's English-heavy AI and software feed. To train on your own SQLite database (`tweets`, `tweet_topics`, `topics`):

```bash
uv run --with torch --with transformers --with scikit-learn --with numpy \
  python3 train.py --db path/to/feed.db --mode prod --out models/noise_filter.nfbin \
  --save-eval-npz parity.npz

uv run --with numpy --with scikit-learn \
  python3 scripts/check_parity.py --db path/to/feed.db --npz parity.npz
```

### Input / output protocol

Stdin takes one tab-separated row per tweet (escape `\`, `\t`, `\n` inside text):

```text
tweet_id	words	media_count	has_links	promoted	likes	retweets	replies	views	author_noise_rate	author_seen	escaped_text
```

Stdout writes:

```text
tweet_id	score	noise	form	electra_score
```

## Credits

- Backbone: [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator)
- Inspiration for tiny local inference: [`mesm-tts`](https://huggingface.co/mesmertech/mesm-tts) and [`webxtract`](https://github.com/taehnkim/webxtract)

## License

MIT
