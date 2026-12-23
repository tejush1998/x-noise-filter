/*
 * tweet-noise-filter: standalone C inference runner (NFB1 format)
 *
 * Self-contained inference engine for a Q4-quantized ELECTRA-Small-13M encoder
 * fused with a 2-layer metadata MLP. Uses streaming zlib decompression and a
 * single flat vocabulary arena. Uses Apple Accelerate on macOS, optional
 * OpenBLAS on Linux, or a portable C fallback.
 *
 * Build:
 *   make                  (auto-detects macOS Accelerate vs Linux)
 *   make USE_OPENBLAS=1   (Linux with OpenBLAS)
 *
 * Stdin protocol (one tab-separated row per line):
 *   tweet_id\twords\tmedia_count\thas_links\tpromoted\tlikes\tretweets\treplies\tviews\tauthor_noise_rate\tauthor_seen\tescaped_text\n
 *
 * Stdout protocol (one tab-separated row per line):
 *   tweet_id\tscore\tnoise\tform\telectra_score\n
 */

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#if defined(__APPLE__) && !defined(NO_ACCELERATE)
#define USE_CBLAS 1
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#elif defined(USE_OPENBLAS)
#define USE_CBLAS 1
#include <cblas.h>
#endif

static const char *FORM_NAMES[7] = {
    "social", "opinion", "news", "launch", "how_to", "data", "mechanism"
};

#define TOKEN_UNK 100
#define TOKEN_CLS 101
#define TOKEN_SEP 102
#define VOCAB_HASH_SIZE 65536
#define VOCAB_HASH_MASK (VOCAB_HASH_SIZE - 1)
#define MAX_LINE_BYTES (128 * 1024)
#define MAX_WORD_BYTES 512

typedef struct {
    int rows;
    int cols;
    float *scales;    /* length = rows */
    uint8_t *packed;  /* length = (rows * cols + 1) / 2 */
} Q4Matrix;

typedef struct {
    Q4Matrix query_weight;
    float *query_bias;
    Q4Matrix key_weight;
    float *key_bias;
    Q4Matrix value_weight;
    float *value_bias;
    Q4Matrix attn_out_weight;
    float *attn_out_bias;
    float *attn_ln_weight;
    float *attn_ln_bias;

    Q4Matrix ffn_inter_weight;
    float *ffn_inter_bias;
    Q4Matrix ffn_out_weight;
    float *ffn_out_bias;
    float *ffn_ln_weight;
    float *ffn_ln_bias;
} EncoderLayer;

typedef struct {
    uint32_t offset;  /* offset into vocab_arena */
    uint16_t length;
    int32_t token_id; /* -1 = empty */
} VocabSlot;

typedef struct {
    int vocab_size;
    int emb_dim;
    int hidden_dim;
    int num_layers;
    int num_heads;
    int inter_dim;
    int max_seq_len;
    int meta_input_dim;
    int meta_hidden1;
    int meta_hidden2;
    float default_threshold;

    char *vocab_arena;
    VocabSlot hash_table[VOCAB_HASH_SIZE];

    Q4Matrix word_emb;
    float *pos_plus_type0;
    float *emb_ln_weight;
    float *emb_ln_bias;
    Q4Matrix emb_proj_weight;
    float *emb_proj_bias;

    EncoderLayer *layers;

    float *pool_ln_weight;
    float *pool_ln_bias;
    float *head_noise_weight;
    float head_noise_bias;
    float *head_form_weight;
    float *head_form_bias;
    float *head_rel_weight;
    float head_rel_bias;
    float *head_junk_weight;
    float head_junk_bias;

    /* Metadata fusion 2-layer MLP */
    float *meta_mean;
    float *meta_std;
    float *meta_w1;
    float *meta_b1;
    float *meta_w2;
    float *meta_b2;
    float *meta_w3;
    float meta_b3;
    float blend_weight_electra;

    /* Single reusable dequantized weight scratch buffer (inter_dim * hidden_dim) */
    float *dequant_scratch;
} NoiseModel;

typedef struct {
    float *hidden;       /* max_seq_len * hidden_dim */
    float *q_buf;        /* max_seq_len * hidden_dim */
    float *k_buf;        /* max_seq_len * hidden_dim */
    float *v_buf;        /* max_seq_len * hidden_dim */
    float *attn_ctx;     /* max_seq_len * hidden_dim */
    float *attn_proj;    /* max_seq_len * hidden_dim */
    float *ffn_buf;      /* max_seq_len * inter_dim */
    float *scores;       /* max_seq_len * max_seq_len */
    float *emb_buf;      /* max_seq_len * emb_dim */
} WorkBuf;

/* ---- Streaming gzip binary reader (no full-file temp buffer) ---- */

typedef struct {
    gzFile gz;
} StreamReader;

static void die(const char *msg) {
    fprintf(stderr, "noise-filter error: %s\n", msg);
    exit(1);
}

static void read_bytes(StreamReader *reader, void *dst, size_t count) {
    uint8_t *out = (uint8_t *)dst;
    size_t remaining = count;
    while (remaining > 0) {
        unsigned int chunk = (remaining > 1048576u) ? 1048576u : (unsigned int)remaining;
        int bytes_read = gzread(reader->gz, out, chunk);
        if (bytes_read <= 0) {
            die("unexpected EOF or gzip error while streaming model binary");
        }
        out += bytes_read;
        remaining -= (size_t)bytes_read;
    }
}

static uint32_t read_u32(StreamReader *reader) {
    uint32_t value = 0;
    read_bytes(reader, &value, sizeof(value));
    return value;
}

static uint16_t read_u16(StreamReader *reader) {
    uint16_t value = 0;
    read_bytes(reader, &value, sizeof(value));
    return value;
}

static float read_f32(StreamReader *reader) {
    float value = 0.0f;
    read_bytes(reader, &value, sizeof(value));
    return value;
}

static float *read_f32_array(StreamReader *reader, size_t count) {
    float *arr = (float *)malloc(count * sizeof(float));
    if (!arr) {
        die("out of memory allocating float array");
    }
    read_bytes(reader, arr, count * sizeof(float));
    return arr;
}

static Q4Matrix read_q4_matrix(StreamReader *reader, int rows, int cols) {
    Q4Matrix mat;
    mat.rows = rows;
    mat.cols = cols;
    mat.scales = read_f32_array(reader, (size_t)rows);
    size_t packed_len = ((size_t)rows * (size_t)cols + 1) / 2;
    mat.packed = (uint8_t *)malloc(packed_len);
    if (!mat.packed) {
        die("out of memory allocating Q4 matrix");
    }
    read_bytes(reader, mat.packed, packed_len);
    return mat;
}

/* ---- Vocabulary hash table and WordPiece tokenizer ---- */

static uint32_t fnv1a_hash(const char *str, size_t len) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        hash ^= (uint8_t)str[i];
        hash *= 16777619u;
    }
    return hash;
}

static void vocab_insert(NoiseModel *model, uint32_t offset, uint16_t len, int token_id) {
    const char *token = model->vocab_arena + offset;
    uint32_t slot = fnv1a_hash(token, len) & VOCAB_HASH_MASK;
    while (model->hash_table[slot].token_id >= 0) {
        slot = (slot + 1) & VOCAB_HASH_MASK;
    }
    model->hash_table[slot].offset = offset;
    model->hash_table[slot].length = len;
    model->hash_table[slot].token_id = token_id;
}

static int vocab_lookup(const NoiseModel *model, const char *str, size_t len) {
    uint32_t slot = fnv1a_hash(str, len) & VOCAB_HASH_MASK;
    while (model->hash_table[slot].token_id >= 0) {
        if (model->hash_table[slot].length == len &&
            memcmp(model->vocab_arena + model->hash_table[slot].offset, str, len) == 0) {
            return model->hash_table[slot].token_id;
        }
        slot = (slot + 1) & VOCAB_HASH_MASK;
    }
    return -1;
}

static int is_ascii_punct(unsigned char ch) {
    return (ch >= 33 && ch <= 47) || (ch >= 58 && ch <= 64) ||
           (ch >= 91 && ch <= 96) || (ch >= 123 && ch <= 126);
}

/* Decode one UTF-8 codepoint; returns byte length (1..4). */
static int decode_utf8(const unsigned char *ptr, uint32_t *out_cp) {
    unsigned char byte0 = ptr[0];
    if (byte0 < 0x80) {
        *out_cp = byte0;
        return 1;
    }
    if ((byte0 & 0xE0) == 0xC0 && ptr[1]) {
        *out_cp = ((uint32_t)(byte0 & 0x1F) << 6) | (uint32_t)(ptr[1] & 0x3F);
        return 2;
    }
    if ((byte0 & 0xF0) == 0xE0 && ptr[1] && ptr[2]) {
        *out_cp = ((uint32_t)(byte0 & 0x0F) << 12) |
                  ((uint32_t)(ptr[1] & 0x3F) << 6) |
                  (uint32_t)(ptr[2] & 0x3F);
        return 3;
    }
    if ((byte0 & 0xF8) == 0xF0 && ptr[1] && ptr[2] && ptr[3]) {
        *out_cp = ((uint32_t)(byte0 & 0x07) << 18) |
                  ((uint32_t)(ptr[1] & 0x3F) << 12) |
                  ((uint32_t)(ptr[2] & 0x3F) << 6) |
                  (uint32_t)(ptr[3] & 0x3F);
        return 4;
    }
    *out_cp = 0xFFFD;
    return 1;
}

static int is_unicode_split_char(uint32_t cp) {
    /* Match BERT/ELECTRA BasicTokenizer: split on CJK, Unicode punctuation, symbols, and emojis */
    if ((cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x3000 && cp <= 0x303F) ||
        (cp >= 0xFF00 && cp <= 0xFFEF)) {
        return 1;
    }
    if ((cp >= 0x2000 && cp <= 0x206F) ||
        (cp >= 0x00A1 && cp <= 0x00BF) ||
        (cp >= 0x2190 && cp <= 0x27BF) ||
        (cp >= 0x1F300 && cp <= 0x1FAFF)) {
        return 1;
    }
    return 0;
}

static void wordpiece_emit(const NoiseModel *model, const char *word, size_t word_len,
                           int *out_ids, int *out_len, int max_tokens) {
    if (word_len == 0 || *out_len >= max_tokens) {
        return;
    }
    if (word_len > 200) {
        out_ids[(*out_len)++] = TOKEN_UNK;
        return;
    }
    int sub_ids[128];
    int sub_count = 0;
    size_t start = 0;
    int is_bad = 0;
    char candidate[MAX_WORD_BYTES];

    while (start < word_len) {
        size_t end = word_len;
        int matched_id = -1;
        while (start < end) {
            size_t piece_len = end - start;
            if (start > 0) {
                candidate[0] = '#';
                candidate[1] = '#';
                memcpy(candidate + 2, word + start, piece_len);
                matched_id = vocab_lookup(model, candidate, piece_len + 2);
            } else {
                matched_id = vocab_lookup(model, word + start, piece_len);
            }
            if (matched_id >= 0) {
                break;
            }
            end--;
        }
        if (matched_id < 0 || sub_count >= 128) {
            is_bad = 1;
            break;
        }
        sub_ids[sub_count++] = matched_id;
        start = end;
    }

    if (is_bad) {
        out_ids[(*out_len)++] = TOKEN_UNK;
    } else {
        for (int i = 0; i < sub_count && *out_len < max_tokens; i++) {
            out_ids[(*out_len)++] = sub_ids[i];
        }
    }
}

static int tokenize_wordpiece(const NoiseModel *model, const char *text, int *out_ids) {
    int max_body = model->max_seq_len - 2;
    int count = 0;
    out_ids[count++] = TOKEN_CLS;

    char word_buf[MAX_WORD_BYTES];
    size_t word_len = 0;
    const unsigned char *ptr = (const unsigned char *)text;

    while (*ptr && count < max_body + 1) {
        uint32_t cp = 0;
        int char_bytes = decode_utf8(ptr, &cp);

        if (cp <= 0x20 || cp == 0x7F || cp == 0x00A0) {
            wordpiece_emit(model, word_buf, word_len, out_ids, &count, max_body + 1);
            word_len = 0;
            ptr += char_bytes;
            continue;
        }

        if (char_bytes == 1 && is_ascii_punct((unsigned char)cp)) {
            wordpiece_emit(model, word_buf, word_len, out_ids, &count, max_body + 1);
            word_len = 0;
            char punct_ch = (char)cp;
            wordpiece_emit(model, &punct_ch, 1, out_ids, &count, max_body + 1);
            ptr += 1;
            continue;
        }

        if (is_unicode_split_char(cp)) {
            wordpiece_emit(model, word_buf, word_len, out_ids, &count, max_body + 1);
            word_len = 0;
            wordpiece_emit(model, (const char *)ptr, (size_t)char_bytes, out_ids, &count, max_body + 1);
            ptr += char_bytes;
            continue;
        }

        if (word_len + (size_t)char_bytes < MAX_WORD_BYTES - 4) {
            if (char_bytes == 1) {
                word_buf[word_len++] = (char)tolower((unsigned char)cp);
            } else {
                memcpy(word_buf + word_len, ptr, (size_t)char_bytes);
                word_len += (size_t)char_bytes;
            }
        }
        ptr += char_bytes;
    }

    if (word_len > 0 && count < max_body + 1) {
        wordpiece_emit(model, word_buf, word_len, out_ids, &count, max_body + 1);
    }
    out_ids[count++] = TOKEN_SEP;
    return count;
}

/* ---- Q4 dequantization and math kernels ---- */

static void dequantize_q4_row(const Q4Matrix *mat, int row_idx, float *dst) {
    float scale = mat->scales[row_idx];
    int cols = mat->cols;
    size_t byte_offset = ((size_t)row_idx * (size_t)cols) >> 1;
    const uint8_t *src = mat->packed + byte_offset;
    int pairs = cols >> 1;
    for (int i = 0; i < pairs; i++) {
        uint8_t byte_val = src[i];
        dst[2 * i] = (float)((int)(byte_val >> 4) - 8) * scale;
        dst[2 * i + 1] = (float)((int)(byte_val & 0x0F) - 8) * scale;
    }
    if (cols & 1) {
        uint8_t byte_val = src[pairs];
        dst[cols - 1] = (float)((int)(byte_val >> 4) - 8) * scale;
    }
}

static void dequantize_q4_full(const Q4Matrix *mat, float *dst) {
    int rows = mat->rows;
    int cols = mat->cols;
    int pairs = cols >> 1;
    const uint8_t *src = mat->packed;
    for (int row = 0; row < rows; row++) {
        float scale = mat->scales[row];
        float *out_row = dst + (size_t)row * (size_t)cols;
        for (int i = 0; i < pairs; i++) {
            uint8_t byte_val = src[i];
            out_row[2 * i] = (float)((int)(byte_val >> 4) - 8) * scale;
            out_row[2 * i + 1] = (float)((int)(byte_val & 0x0F) - 8) * scale;
        }
        src += pairs;
    }
}

/* output[seq_len, out_dim] = input[seq_len, in_dim] @ weight[out_dim, in_dim]^T + bias */
static void linear_q4(const NoiseModel *model, const float *input, int seq_len,
                      const Q4Matrix *weight, const float *bias, float *output) {
    int out_dim = weight->rows;
    int in_dim = weight->cols;
    dequantize_q4_full(weight, model->dequant_scratch);

#ifdef USE_CBLAS
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        seq_len, out_dim, in_dim,
        1.0f, input, in_dim,
        model->dequant_scratch, in_dim,
        0.0f, output, out_dim
    );
#else
    for (int row = 0; row < seq_len; row++) {
        const float *input_row = input + (size_t)row * (size_t)in_dim;
        for (int out_idx = 0; out_idx < out_dim; out_idx++) {
            const float *weight_row = model->dequant_scratch + (size_t)out_idx * (size_t)in_dim;
            float sum = 0.0f;
            for (int col = 0; col < in_dim; col++) {
                sum += input_row[col] * weight_row[col];
            }
            output[(size_t)row * (size_t)out_dim + (size_t)out_idx] = sum;
        }
    }
#endif

    for (int row = 0; row < seq_len; row++) {
        float *out_row = output + (size_t)row * (size_t)out_dim;
        for (int out_idx = 0; out_idx < out_dim; out_idx++) {
            out_row[out_idx] += bias[out_idx];
        }
    }
}

static void layer_norm_inplace(float *data, int seq_len, int dim,
                               const float *gamma, const float *beta) {
    const float eps = 1e-12f;
    for (int row = 0; row < seq_len; row++) {
        float *vec = data + (size_t)row * (size_t)dim;
        float mean = 0.0f;
        for (int i = 0; i < dim; i++) {
            mean += vec[i];
        }
        mean /= (float)dim;

        float var = 0.0f;
        for (int i = 0; i < dim; i++) {
            float diff = vec[i] - mean;
            var += diff * diff;
        }
        var /= (float)dim;
        float inv_std = 1.0f / sqrtf(var + eps);

        for (int i = 0; i < dim; i++) {
            vec[i] = (vec[i] - mean) * inv_std * gamma[i] + beta[i];
        }
    }
}

static void gelu_inplace(float *data, int count) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int i = 0; i < count; i++) {
        float val = data[i];
        data[i] = 0.5f * val * (1.0f + erff(val * inv_sqrt2));
    }
}

static float sigmoidf_safe(float val) {
    if (val < -20.0f) return 1e-9f;
    if (val > 20.0f) return 1.0f - 1e-9f;
    return 1.0f / (1.0f + expf(-val));
}

static float logitf_safe(float prob) {
    if (prob < 1e-5f) prob = 1e-5f;
    if (prob > 1.0f - 1e-5f) prob = 1.0f - 1e-5f;
    return logf(prob / (1.0f - prob));
}

static float dot_f32(const float *left, const float *right, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        sum += left[i] * right[i];
    }
    return sum;
}

/* ---- ELECTRA-Small-13M forward pass ---- */

static void electra_forward(const NoiseModel *model, WorkBuf *buf,
                            const int *token_ids, int seq_len,
                            float *out_noise_prob, float *out_form_probs,
                            float *out_rel_prob, float *out_junk_prob) {
    int emb_dim = model->emb_dim;
    int hidden_dim = model->hidden_dim;
    int inter_dim = model->inter_dim;
    int num_heads = model->num_heads;
    int head_dim = hidden_dim / num_heads;
    float attn_scale = 1.0f / sqrtf((float)head_dim);

    /* 1. Word + Position + TokenType0 embeddings -> LayerNorm(128) */
    for (int pos = 0; pos < seq_len; pos++) {
        int tid = token_ids[pos];
        if (tid < 0 || tid >= model->vocab_size) {
            tid = TOKEN_UNK;
        }
        float *dst = buf->emb_buf + (size_t)pos * (size_t)emb_dim;
        dequantize_q4_row(&model->word_emb, tid, dst);
        const float *pos_vec = model->pos_plus_type0 + (size_t)pos * (size_t)emb_dim;
        for (int dim = 0; dim < emb_dim; dim++) {
            dst[dim] += pos_vec[dim];
        }
    }
    layer_norm_inplace(buf->emb_buf, seq_len, emb_dim, model->emb_ln_weight, model->emb_ln_bias);

    /* 2. Embedding projection 128 -> 256 */
    linear_q4(model, buf->emb_buf, seq_len, &model->emb_proj_weight, model->emb_proj_bias, buf->hidden);

    /* 3. 12 Transformer encoder layers */
    for (int layer_idx = 0; layer_idx < model->num_layers; layer_idx++) {
        const EncoderLayer *layer = &model->layers[layer_idx];

        linear_q4(model, buf->hidden, seq_len, &layer->query_weight, layer->query_bias, buf->q_buf);
        linear_q4(model, buf->hidden, seq_len, &layer->key_weight, layer->key_bias, buf->k_buf);
        linear_q4(model, buf->hidden, seq_len, &layer->value_weight, layer->value_bias, buf->v_buf);

        for (int head = 0; head < num_heads; head++) {
            int head_offset = head * head_dim;

            for (int query_idx = 0; query_idx < seq_len; query_idx++) {
                const float *query_vec = buf->q_buf + (size_t)query_idx * (size_t)hidden_dim + head_offset;
                float *score_row = buf->scores + (size_t)query_idx * (size_t)seq_len;
                float max_score = -1e30f;

                for (int key_idx = 0; key_idx < seq_len; key_idx++) {
                    const float *key_vec = buf->k_buf + (size_t)key_idx * (size_t)hidden_dim + head_offset;
                    float score = dot_f32(query_vec, key_vec, head_dim) * attn_scale;
                    score_row[key_idx] = score;
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                float exp_sum = 0.0f;
                for (int key_idx = 0; key_idx < seq_len; key_idx++) {
                    float exp_val = expf(score_row[key_idx] - max_score);
                    score_row[key_idx] = exp_val;
                    exp_sum += exp_val;
                }
                float inv_sum = 1.0f / exp_sum;
                for (int key_idx = 0; key_idx < seq_len; key_idx++) {
                    score_row[key_idx] *= inv_sum;
                }

                float *ctx_vec = buf->attn_ctx + (size_t)query_idx * (size_t)hidden_dim + head_offset;
                memset(ctx_vec, 0, (size_t)head_dim * sizeof(float));
                for (int key_idx = 0; key_idx < seq_len; key_idx++) {
                    float attn_weight = score_row[key_idx];
                    const float *value_vec = buf->v_buf + (size_t)key_idx * (size_t)hidden_dim + head_offset;
                    for (int dim = 0; dim < head_dim; dim++) {
                        ctx_vec[dim] += attn_weight * value_vec[dim];
                    }
                }
            }
        }

        /* Attention output projection + residual + LayerNorm */
        linear_q4(model, buf->attn_ctx, seq_len, &layer->attn_out_weight, layer->attn_out_bias, buf->attn_proj);
        int total_hidden = seq_len * hidden_dim;
        for (int i = 0; i < total_hidden; i++) {
            buf->hidden[i] += buf->attn_proj[i];
        }
        layer_norm_inplace(buf->hidden, seq_len, hidden_dim, layer->attn_ln_weight, layer->attn_ln_bias);

        /* FFN intermediate (256 -> 1024) + GELU + output (1024 -> 256) + residual + LayerNorm */
        linear_q4(model, buf->hidden, seq_len, &layer->ffn_inter_weight, layer->ffn_inter_bias, buf->ffn_buf);
        gelu_inplace(buf->ffn_buf, seq_len * inter_dim);
        linear_q4(model, buf->ffn_buf, seq_len, &layer->ffn_out_weight, layer->ffn_out_bias, buf->attn_proj);
        for (int i = 0; i < total_hidden; i++) {
            buf->hidden[i] += buf->attn_proj[i];
        }
        layer_norm_inplace(buf->hidden, seq_len, hidden_dim, layer->ffn_ln_weight, layer->ffn_ln_bias);
    }

    /* 4. Concat(CLS, mean_pool) -> LayerNorm(512) -> Multi-task heads */
    float pooled[512];
    memcpy(pooled, buf->hidden, (size_t)hidden_dim * sizeof(float));
    memset(pooled + hidden_dim, 0, (size_t)hidden_dim * sizeof(float));
    for (int pos = 0; pos < seq_len; pos++) {
        const float *row = buf->hidden + (size_t)pos * (size_t)hidden_dim;
        for (int dim = 0; dim < hidden_dim; dim++) {
            pooled[hidden_dim + dim] += row[dim];
        }
    }
    float inv_len = 1.0f / (float)seq_len;
    for (int dim = 0; dim < hidden_dim; dim++) {
        pooled[hidden_dim + dim] *= inv_len;
    }

    int pool_dim = hidden_dim * 2;
    layer_norm_inplace(pooled, 1, pool_dim, model->pool_ln_weight, model->pool_ln_bias);

    float logit_noise = dot_f32(pooled, model->head_noise_weight, pool_dim) + model->head_noise_bias;
    *out_noise_prob = sigmoidf_safe(logit_noise);

    float form_logits[7];
    float max_form = -1e30f;
    for (int form_idx = 0; form_idx < 7; form_idx++) {
        form_logits[form_idx] = dot_f32(pooled, model->head_form_weight + (size_t)form_idx * (size_t)pool_dim, pool_dim) +
                                model->head_form_bias[form_idx];
        if (form_logits[form_idx] > max_form) {
            max_form = form_logits[form_idx];
        }
    }
    float form_sum = 0.0f;
    for (int form_idx = 0; form_idx < 7; form_idx++) {
        out_form_probs[form_idx] = expf(form_logits[form_idx] - max_form);
        form_sum += out_form_probs[form_idx];
    }
    for (int form_idx = 0; form_idx < 7; form_idx++) {
        out_form_probs[form_idx] /= form_sum;
    }

    float logit_rel = dot_f32(pooled, model->head_rel_weight, pool_dim) + model->head_rel_bias;
    *out_rel_prob = sigmoidf_safe(logit_rel);

    float logit_junk = dot_f32(pooled, model->head_junk_weight, pool_dim) + model->head_junk_bias;
    *out_junk_prob = sigmoidf_safe(logit_junk);
}

/* ---- Linguistic & metadata features (matches train.py) ---- */

static int contains_ci(const char *haystack, const char *needle) {
    size_t needle_len = strlen(needle);
    if (needle_len == 0) return 0;
    for (const char *cursor = haystack; *cursor; cursor++) {
        size_t i = 0;
        while (i < needle_len && cursor[i] &&
               tolower((unsigned char)cursor[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == needle_len) {
            return 1;
        }
    }
    return 0;
}

static void extract_meta_features(const char *text, int words, int media_count,
                                  int has_links, int promoted,
                                  float likes, float retweets, float replies, float views,
                                  float author_noise_rate, float author_seen,
                                  float electra_noise, const float *electra_form,
                                  float electra_rel, float electra_junk,
                                  float *out_features) {
    int n_chars = (int)strlen(text);
    int n_lines = 1;
    int n_excl = 0;
    int n_quest = 0;
    int n_colon = 0;
    int n_upper = 0;
    int n_alpha = 0;
    int n_cjk = 0;
    int n_emoji = 0;

    const unsigned char *ptr = (const unsigned char *)text;
    while (*ptr) {
        uint32_t cp = 0;
        int char_bytes = decode_utf8(ptr, &cp);
        if (cp == '\n') n_lines++;
        if (cp == '!' || cp == 0xFF01) n_excl++;
        if (cp == '?' || cp == 0xFF1F) n_quest++;
        if (cp == ':' || cp == 0xFF1A) n_colon++;
        if (cp >= 'A' && cp <= 'Z') {
            n_upper++;
            n_alpha++;
        } else if (cp >= 'a' && cp <= 'z') {
            n_alpha++;
        }
        if (cp >= 0x4E00 && cp <= 0x9FFF) n_cjk++;
        if (cp >= 0x1F300 && cp <= 0x1FAFF) n_emoji++;
        ptr += char_bytes;
    }

    float upper_ratio = (float)n_upper / (float)(n_alpha > 0 ? n_alpha : 1);
    float is_zh = (n_cjk >= 5) ? 1.0f : 0.0f;

    /* Chinese promo / clickbait cues */
    static const char *ZH_BAIT[] = {
        "\xE5\x85\xA8\xE7\xBD\x91",             /* 全网 */
        "\xE7\x99\xBD\xE5\xAB\x96",             /* 白嫖 */
        "\xE7\xBE\x8A\xE6\xAF\x9B",             /* 羊毛 */
        "\xE6\x94\xB6\xE8\x97\x8F",             /* 收藏 */
        "\xE7\x88\x86\xE6\x96\x99",             /* 爆料 */
        "\xE6\x94\xBE\xE6\xB0\xB4",             /* 放水 */
        "\xE7\xA6\x8F\xE5\x88\xA9",             /* 福利 */
        "\xE6\x8A\xBD\xE5\xA5\x96",             /* 抽奖 */
        "\xE9\x99\x90\xE6\x96\xB0\xE7\x94\xA8\xE6\x88\xB7", /* 限新用户 */
        "\xE6\x89\xAB\xE7\xA0\x81",             /* 扫码 */
        "\xE9\xA2\x86\xE5\x8F\x96",             /* 领取 */
        "\xE5\x93\x88\xE5\x93\x88",             /* 哈哈 */
        "\xE7\xAC\x91\xE6\xAD\xBB",             /* 笑死 */
        "\xF0\x9F\x9A\xA8",                     /* 🚨 */
        NULL
    };
    float zh_bait = 0.0f;
    for (int i = 0; ZH_BAIT[i] != NULL; i++) {
        if (strstr(text, ZH_BAIT[i]) != NULL) {
            zh_bait += 1.0f;
        }
    }

    float is_hiring = (contains_ci(text, "we're hiring") || contains_ci(text, "is hiring") ||
                       contains_ci(text, "join our team") || contains_ci(text, "open roles")) ? 1.0f : 0.0f;
    float has_code = (strstr(text, "```") != NULL || strstr(text, "github.com") != NULL ||
                      strstr(text, "=>") != NULL || strstr(text, "def ") != NULL ||
                      strstr(text, "import ") != NULL) ? 1.0f : 0.0f;

    int idx = 0;
    /* 10 ELECTRA multi-task outputs (logit for binary heads, probs for 7 forms) */
    out_features[idx++] = logitf_safe(electra_noise);
    for (int form_idx = 0; form_idx < 7; form_idx++) {
        out_features[idx++] = electra_form[form_idx];
    }
    out_features[idx++] = logitf_safe(electra_rel);
    out_features[idx++] = logitf_safe(electra_junk);

    /* 24 metadata, engagement, author, and zh/promo features */
    out_features[idx++] = log1pf((float)(n_chars > 0 ? n_chars : 0));
    out_features[idx++] = log1pf((float)(words > 0 ? words : 0));
    out_features[idx++] = log1pf((float)n_lines);
    out_features[idx++] = (float)(words <= 10);
    out_features[idx++] = (float)(words >= 45);
    out_features[idx++] = (float)media_count;
    out_features[idx++] = (float)(has_links > 0);
    out_features[idx++] = (float)(promoted > 0);
    out_features[idx++] = log1pf(likes > 0.0f ? likes : 0.0f);
    out_features[idx++] = log1pf(retweets > 0.0f ? retweets : 0.0f);
    out_features[idx++] = log1pf(replies > 0.0f ? replies : 0.0f);
    out_features[idx++] = log1pf(views > 0.0f ? views : 0.0f);
    out_features[idx++] = retweets / (likes + 10.0f);
    out_features[idx++] = replies / (likes + 10.0f);
    out_features[idx++] = likes / (views + 100.0f);
    out_features[idx++] = author_noise_rate;
    out_features[idx++] = log1pf(author_seen > 0.0f ? author_seen : 0.0f);
    out_features[idx++] = is_zh;
    out_features[idx++] = zh_bait;
    out_features[idx++] = (float)n_emoji;
    out_features[idx++] = (float)n_excl;
    out_features[idx++] = (float)n_quest;
    out_features[idx++] = (float)n_colon;
    out_features[idx++] = upper_ratio + 0.5f * is_hiring - 0.3f * has_code;
}

static float run_meta_mlp(const NoiseModel *model, const float *raw_features) {
    int in_dim = model->meta_input_dim;
    int h1_dim = model->meta_hidden1;
    int h2_dim = model->meta_hidden2;

    float scaled[64];
    for (int i = 0; i < in_dim; i++) {
        scaled[i] = (raw_features[i] - model->meta_mean[i]) / model->meta_std[i];
    }

    float hidden1[64];
    for (int out_idx = 0; out_idx < h1_dim; out_idx++) {
        float val = dot_f32(scaled, model->meta_w1 + (size_t)out_idx * (size_t)in_dim, in_dim) +
                    model->meta_b1[out_idx];
        hidden1[out_idx] = (val > 0.0f) ? val : 0.0f;
    }

    float hidden2[64];
    for (int out_idx = 0; out_idx < h2_dim; out_idx++) {
        float val = dot_f32(hidden1, model->meta_w2 + (size_t)out_idx * (size_t)h1_dim, h1_dim) +
                    model->meta_b2[out_idx];
        hidden2[out_idx] = (val > 0.0f) ? val : 0.0f;
    }

    float logit = dot_f32(hidden2, model->meta_w3, h2_dim) + model->meta_b3;
    return sigmoidf_safe(logit);
}

/* ---- Load NFB1 model ---- */

static void load_model(NoiseModel *model, const char *path) {
    memset(model, 0, sizeof(*model));
    for (int i = 0; i < VOCAB_HASH_SIZE; i++) {
        model->hash_table[i].token_id = -1;
    }

    gzFile gz = gzopen(path, "rb");
    if (!gz) {
        die("failed to open model file");
    }
    gzbuffer(gz, 65536);
    StreamReader reader = { gz };

    char magic[4];
    read_bytes(&reader, magic, 4);
    if (memcmp(magic, "NFB1", 4) != 0) {
        die("invalid model magic (expected NFB1)");
    }

    model->vocab_size = (int)read_u32(&reader);
    model->emb_dim = (int)read_u32(&reader);
    model->hidden_dim = (int)read_u32(&reader);
    model->num_layers = (int)read_u32(&reader);
    model->num_heads = (int)read_u32(&reader);
    model->inter_dim = (int)read_u32(&reader);
    model->max_seq_len = (int)read_u32(&reader);
    model->meta_input_dim = (int)read_u32(&reader);
    model->meta_hidden1 = (int)read_u32(&reader);
    model->meta_hidden2 = (int)read_u32(&reader);
    model->default_threshold = read_f32(&reader);

    /* Pack all vocab strings into one flat arena (~240 KB) */
    size_t arena_cap = 320 * 1024;
    size_t arena_len = 0;
    model->vocab_arena = (char *)malloc(arena_cap);
    if (!model->vocab_arena) {
        die("out of memory allocating vocab arena");
    }
    for (int i = 0; i < model->vocab_size; i++) {
        uint16_t str_len = read_u16(&reader);
        if (arena_len + str_len + 1 > arena_cap) {
            arena_cap *= 2;
            char *grown = (char *)realloc(model->vocab_arena, arena_cap);
            if (!grown) die("out of memory growing vocab arena");
            model->vocab_arena = grown;
        }
        read_bytes(&reader, model->vocab_arena + arena_len, str_len);
        model->vocab_arena[arena_len + str_len] = '\0';
        vocab_insert(model, (uint32_t)arena_len, str_len, i);
        arena_len += (size_t)str_len + 1;
    }
    char *shrunk = (char *)realloc(model->vocab_arena, arena_len);
    if (shrunk) {
        model->vocab_arena = shrunk;
    }

    /* Embeddings */
    model->word_emb = read_q4_matrix(&reader, model->vocab_size, model->emb_dim);
    model->pos_plus_type0 = read_f32_array(&reader, (size_t)model->max_seq_len * (size_t)model->emb_dim);
    model->emb_ln_weight = read_f32_array(&reader, (size_t)model->emb_dim);
    model->emb_ln_bias = read_f32_array(&reader, (size_t)model->emb_dim);
    model->emb_proj_weight = read_q4_matrix(&reader, model->hidden_dim, model->emb_dim);
    model->emb_proj_bias = read_f32_array(&reader, (size_t)model->hidden_dim);

    /* Encoder layers */
    model->layers = (EncoderLayer *)calloc((size_t)model->num_layers, sizeof(EncoderLayer));
    if (!model->layers) die("out of memory allocating layers");
    for (int layer_idx = 0; layer_idx < model->num_layers; layer_idx++) {
        EncoderLayer *layer = &model->layers[layer_idx];
        layer->query_weight = read_q4_matrix(&reader, model->hidden_dim, model->hidden_dim);
        layer->query_bias = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->key_weight = read_q4_matrix(&reader, model->hidden_dim, model->hidden_dim);
        layer->key_bias = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->value_weight = read_q4_matrix(&reader, model->hidden_dim, model->hidden_dim);
        layer->value_bias = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->attn_out_weight = read_q4_matrix(&reader, model->hidden_dim, model->hidden_dim);
        layer->attn_out_bias = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->attn_ln_weight = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->attn_ln_bias = read_f32_array(&reader, (size_t)model->hidden_dim);

        layer->ffn_inter_weight = read_q4_matrix(&reader, model->inter_dim, model->hidden_dim);
        layer->ffn_inter_bias = read_f32_array(&reader, (size_t)model->inter_dim);
        layer->ffn_out_weight = read_q4_matrix(&reader, model->hidden_dim, model->inter_dim);
        layer->ffn_out_bias = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->ffn_ln_weight = read_f32_array(&reader, (size_t)model->hidden_dim);
        layer->ffn_ln_bias = read_f32_array(&reader, (size_t)model->hidden_dim);
    }

    /* Multi-task pool + heads */
    int pool_dim = model->hidden_dim * 2;
    model->pool_ln_weight = read_f32_array(&reader, (size_t)pool_dim);
    model->pool_ln_bias = read_f32_array(&reader, (size_t)pool_dim);
    model->head_noise_weight = read_f32_array(&reader, (size_t)pool_dim);
    model->head_noise_bias = read_f32(&reader);
    model->head_form_weight = read_f32_array(&reader, (size_t)7 * (size_t)pool_dim);
    model->head_form_bias = read_f32_array(&reader, 7);
    model->head_rel_weight = read_f32_array(&reader, (size_t)pool_dim);
    model->head_rel_bias = read_f32(&reader);
    model->head_junk_weight = read_f32_array(&reader, (size_t)pool_dim);
    model->head_junk_bias = read_f32(&reader);

    /* Metadata fusion MLP */
    model->meta_mean = read_f32_array(&reader, (size_t)model->meta_input_dim);
    model->meta_std = read_f32_array(&reader, (size_t)model->meta_input_dim);
    model->meta_w1 = read_f32_array(&reader, (size_t)model->meta_hidden1 * (size_t)model->meta_input_dim);
    model->meta_b1 = read_f32_array(&reader, (size_t)model->meta_hidden1);
    model->meta_w2 = read_f32_array(&reader, (size_t)model->meta_hidden2 * (size_t)model->meta_hidden1);
    model->meta_b2 = read_f32_array(&reader, (size_t)model->meta_hidden2);
    model->meta_w3 = read_f32_array(&reader, (size_t)model->meta_hidden2);
    model->meta_b3 = read_f32(&reader);
    model->blend_weight_electra = read_f32(&reader);

    gzclose(gz);

    model->dequant_scratch = (float *)malloc((size_t)model->inter_dim * (size_t)model->hidden_dim * sizeof(float));
    if (!model->dequant_scratch) die("out of memory allocating dequant scratch");
}

static void init_workbuf(const NoiseModel *model, WorkBuf *buf) {
    size_t seq = (size_t)model->max_seq_len;
    size_t hid = (size_t)model->hidden_dim;
    size_t inter = (size_t)model->inter_dim;
    size_t emb = (size_t)model->emb_dim;

    buf->hidden = (float *)malloc(seq * hid * sizeof(float));
    buf->q_buf = (float *)malloc(seq * hid * sizeof(float));
    buf->k_buf = (float *)malloc(seq * hid * sizeof(float));
    buf->v_buf = (float *)malloc(seq * hid * sizeof(float));
    buf->attn_ctx = (float *)malloc(seq * hid * sizeof(float));
    buf->attn_proj = (float *)malloc(seq * hid * sizeof(float));
    buf->ffn_buf = (float *)malloc(seq * inter * sizeof(float));
    buf->scores = (float *)malloc(seq * seq * sizeof(float));
    buf->emb_buf = (float *)malloc(seq * emb * sizeof(float));
}

static void unescape_field(const char *src, char *dst, size_t max_len) {
    size_t out_idx = 0;
    for (size_t i = 0; src[i] && out_idx + 1 < max_len; i++) {
        if (src[i] == '\\' && src[i + 1]) {
            if (src[i + 1] == 'n') {
                dst[out_idx++] = '\n';
                i++;
                continue;
            }
            if (src[i + 1] == 't') {
                dst[out_idx++] = '\t';
                i++;
                continue;
            }
            if (src[i + 1] == 'r') {
                dst[out_idx++] = ' ';
                i++;
                continue;
            }
            if (src[i + 1] == '\\') {
                dst[out_idx++] = '\\';
                i++;
                continue;
            }
        }
        dst[out_idx++] = src[i];
    }
    dst[out_idx] = '\0';
}

/* Replace http:// / https:// URLs with [URL] to match train.py input format. */
static void replace_urls(const char *src, char *dst, size_t max_len) {
    size_t out_idx = 0;
    size_t i = 0;
    while (src[i] && out_idx + 6 < max_len) {
        if (strncmp(src + i, "http://", 7) == 0 || strncmp(src + i, "https://", 8) == 0) {
            memcpy(dst + out_idx, "[URL]", 5);
            out_idx += 5;
            while (src[i] && !isspace((unsigned char)src[i])) {
                i++;
            }
            continue;
        }
        dst[out_idx++] = src[i++];
    }
    dst[out_idx] = '\0';
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <noise_filter.nfbin> [threshold]\n", argv[0]);
        return 1;
    }

    NoiseModel model;
    load_model(&model, argv[1]);
    float threshold = (argc >= 3) ? strtof(argv[2], NULL) : model.default_threshold;

    WorkBuf work;
    init_workbuf(&model, &work);

    char *line = (char *)malloc(MAX_LINE_BYTES);
    char *raw_text = (char *)malloc(MAX_LINE_BYTES);
    char *clean_text = (char *)malloc(MAX_LINE_BYTES);
    char *formatted = (char *)malloc(MAX_LINE_BYTES);
    int *token_ids = (int *)malloc((size_t)model.max_seq_len * sizeof(int));

    while (fgets(line, MAX_LINE_BYTES, stdin) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) {
            continue;
        }

        char *fields[12];
        int field_count = 0;
        char *cursor = line;
        fields[field_count++] = cursor;
        while (*cursor && field_count < 12) {
            if (*cursor == '\t') {
                *cursor = '\0';
                fields[field_count++] = cursor + 1;
            }
            cursor++;
        }
        if (field_count < 12) {
            continue;
        }

        const char *tweet_id = fields[0];
        int words = atoi(fields[1]);
        int media_count = atoi(fields[2]);
        int has_links = atoi(fields[3]);
        int promoted = atoi(fields[4]);
        float likes = strtof(fields[5], NULL);
        float retweets = strtof(fields[6], NULL);
        float replies = strtof(fields[7], NULL);
        float views = strtof(fields[8], NULL);
        float author_noise_rate = strtof(fields[9], NULL);
        float author_seen = strtof(fields[10], NULL);
        unescape_field(fields[11], raw_text, MAX_LINE_BYTES);

        replace_urls(raw_text, clean_text, MAX_LINE_BYTES);
        snprintf(formatted, MAX_LINE_BYTES, "[%dw|m%d] %s", words, media_count, clean_text);

        int seq_len = tokenize_wordpiece(&model, formatted, token_ids);

        float electra_noise = 0.5f;
        float electra_form[7];
        float electra_rel = 0.5f;
        float electra_junk = 0.5f;
        electra_forward(&model, &work, token_ids, seq_len,
                        &electra_noise, electra_form, &electra_rel, &electra_junk);

        float meta_features[64];
        extract_meta_features(raw_text, words, media_count, has_links, promoted,
                              likes, retweets, replies, views,
                              author_noise_rate, author_seen,
                              electra_noise, electra_form, electra_rel, electra_junk,
                              meta_features);

        float meta_prob = run_meta_mlp(&model, meta_features);
        float weight_electra = model.blend_weight_electra;
        float final_score = sigmoidf_safe(weight_electra * logitf_safe(electra_noise) +
                                          (1.0f - weight_electra) * logitf_safe(meta_prob));

        int best_form = 0;
        for (int form_idx = 1; form_idx < 7; form_idx++) {
            if (electra_form[form_idx] > electra_form[best_form]) {
                best_form = form_idx;
            }
        }
        int is_noise = (final_score >= threshold) ? 1 : 0;

        printf("%s\t%.4f\t%d\t%s\t%.4f\n",
               tweet_id, final_score, is_noise, FORM_NAMES[best_form], electra_noise);
    }

    fflush(stdout);
    return 0;
}
