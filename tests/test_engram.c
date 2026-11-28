#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "ds4_engram.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static ds4_engram_layout layout(void) {
    static uint32_t map[256];
    for (int i = 0; i < 256; i++) map[i] = i / 2;
    ds4_engram_layout l = {.token_map = map, .vocab_size = 256,
                           .compressed_vocab_size = 128, .pad_id = 1};
    for (int layer = 0; layer < 2; layer++) {
        for (int j = 0; j < 4; j++)
            l.multipliers[layer][j] = 35184372088831ull - 2 * (j + 4 * layer);
        for (int j = 0; j < 24; j++) {
            l.primes[layer][j] = 16000057;
            l.rows[layer] += l.primes[layer][j];
        }
    }
    return l;
}

/* Independent full-history formulation: no rolling state or reuse of hashes. */
static void reference(const ds4_engram_layout *l, const int *tokens,
                      const uint8_t *mask, int count, uint32_t *out) {
    for (int pos = 0; pos < count; pos++) {
        for (int layer = 0; layer < 2; layer++) {
            uint32_t offset = 0;
            for (int col = 0; col < 24; col++) {
                __uint128_t hash = 0;
                bool blocked = false;
                for (int shift = 0; shift < col / 8 + 2; shift++) {
                    int p = pos - shift;
                    blocked |= p < 0 || (mask && !mask[p]);
                    uint32_t id = blocked ? l->pad_id : l->token_map[tokens[p]];
                    hash ^= (__uint128_t)id * l->multipliers[layer][shift];
                }
                *out++ = (uint32_t)(hash % l->primes[layer][col]) + offset;
                offset += l->primes[layer][col];
            }
        }
    }
}

static void test_hash(void) {
    enum {N = 513, WIDTH = 48};
    ds4_engram_layout l = layout();
    assert(ds4_engram_layout_valid(&l));
    ds4_engram_layout bad = l;
    bad.multipliers[1][3] = UINT64_MAX;
    assert(!ds4_engram_layout_valid(&bad));
    bad = l;
    bad.rows[0]--;
    assert(!ds4_engram_layout_valid(&bad));
    bad = l;
    bad.primes[0][0] = 0;
    assert(!ds4_engram_layout_valid(&bad));
    int tokens[N];
    uint8_t mask[N];
    uint32_t expected[N * WIDTH], actual[N * WIDTH];
    for (int i = 0; i < N; i++) {
        tokens[i] = (i * 97 + i / 3) % 256;
        mask[i] = (i % 17 != 0 && (i < 125 || i > 131));
    }
    for (int masked = 0; masked < 2; masked++) {
        const uint8_t *m = masked ? mask : NULL;
        reference(&l, tokens, m, N, expected);
        for (int chunk = 1; chunk <= N; chunk++) {
            ds4_engram_history h;
            ds4_engram_history_reset(&h);
            for (int i = 0; i < N; i += chunk) {
                int n = N - i < chunk ? N - i : chunk;
                ds4_engram_history snapshot = h;
                assert(ds4_engram_hash(&l, &h, tokens + i, m ? m + i : NULL,
                                       n, actual + i * WIDTH));
                ds4_engram_history after = h;
                h = snapshot;
                assert(ds4_engram_hash(&l, &h, tokens + i, m ? m + i : NULL,
                                       n, actual + i * WIDTH));
                assert(memcmp(&h, &after, sizeof(h)) == 0);
            }
            assert(memcmp(actual, expected, sizeof(actual)) == 0);
        }
    }
    ds4_engram_history h, before;
    ds4_engram_history_reset(&h);
    before = h;
    int invalid[] = {0, 256};
    assert(!ds4_engram_hash(&l, &h, invalid, NULL, 2, actual));
    assert(memcmp(&h, &before, sizeof(h)) == 0);
    invalid[1] = -1;
    assert(!ds4_engram_hash(&l, &h, invalid, NULL, 2, actual));
    assert(ds4_engram_hash(&l, &h, NULL, NULL, 0, NULL));
    assert(!ds4_engram_hash(&l, &h, tokens, NULL, SIZE_MAX, actual));
    h.tail[0] = 128;
    assert(!ds4_engram_hash(&l, &h, tokens, NULL, 1, actual));
}

static void test_rows(void) {
    char path[] = "/tmp/ds4-engram-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    /* Exercise offsets beyond 32 bits without allocating a large file. */
    const uint64_t offset = (1ull << 33) + 32;
    uint8_t raw[3][DS4_ENGRAM_ROW_BYTES];
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < 256; i++) raw[r][i] = i;
        raw[r][127] = 0;
        raw[r][255] = 128;
        for (int i = 0; i < 8; i++) raw[r][256 + i] = 126 + r;
    }
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    ds4_engram_table t;
    assert(ds4_engram_table_open(&t, path, offset, 3));
    assert(fcntl(t.fd, F_GETFD) & FD_CLOEXEC);
    uint32_t rows[] = {2, 0, 2, 1};
    float out[4 * 256];
    assert(ds4_engram_read(&t, rows, 4, out));
    for (int r = 0; r < 4; r++) {
        for (int i = 0; i < 256; i++) {
            int code = raw[rows[r]][i], exponent = (code >> 3) & 15;
            double v = exponent ? (1 + (code & 7) / 8.) * pow(2., exponent - 7) :
                                  (code & 7) / 512.;
            if (code & 128) v = -v;
            v *= pow(2., (int)rows[r] - 1);
            assert(out[r * 256 + i] == (float)v);
            if (!v) assert(!!signbit(out[r * 256 + i]) == !!(code & 128));
        }
    }
    enum { TOKENS = 2051, STRIDE = 48, WIDTH = DS4_ENGRAM_COLS * DS4_ENGRAM_DIM };
    uint32_t *batch_ids = malloc((size_t)TOKENS * STRIDE * sizeof(*batch_ids));
    float *batch = malloc(((size_t)TOKENS * WIDTH + 1) * sizeof(*batch));
    assert(batch_ids && batch);
    for (size_t i = 0; i < (size_t)TOKENS * STRIDE; i++) batch_ids[i] = UINT32_MAX;
    for (size_t i = 0; i < TOKENS; i++)
        for (size_t j = 0; j < DS4_ENGRAM_COLS; j++)
            batch_ids[i * STRIDE + j] = (i * 7 + j * 11) % 3;
    const size_t sizes[] = {1, 2, 31, 65, 257, 2047, 2048, 2049, TOKENS};
    float expected[3][DS4_ENGRAM_DIM];
    const uint32_t all_rows[] = {0, 1, 2};
    assert(ds4_engram_read(&t, all_rows, 3, &expected[0][0]));
    for (size_t n = 0; n < sizeof(sizes) / sizeof(*sizes); n++) {
        size_t count = sizes[n];
        batch[count * WIDTH] = 123456.0f;
        assert(ds4_engram_read_batch(&t, batch_ids, count, STRIDE, batch));
        for (size_t i = 0; i < count; i++) {
            for (size_t j = 0; j < DS4_ENGRAM_COLS; j++) {
                assert(memcmp(batch + i * WIDTH + j * DS4_ENGRAM_DIM,
                    expected[batch_ids[i * STRIDE + j]], sizeof(expected[0])) == 0);
            }
        }
        assert(batch[count * WIDTH] == 123456.0f);
    }
    assert(ds4_engram_read_batch(&t, NULL, 0, 0, NULL));
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, 23, batch) && errno == EINVAL);
    assert(!ds4_engram_read_batch(&t, batch_ids, 2, SIZE_MAX, batch) && errno == EINVAL);
    assert(!ds4_engram_read_batch(&t, batch_ids, SIZE_MAX, STRIDE, batch) && errno == EINVAL);
    batch_ids[(TOKENS - 1) * STRIDE] = 3;
    batch[0] = 123456.0f;
    assert(!ds4_engram_read_batch(&t, batch_ids, TOKENS, STRIDE, batch) && errno == EINVAL);
    assert(batch[0] == 123456.0f);
    batch_ids[(TOKENS - 1) * STRIDE] = 0;
    uint32_t bad = 3;
    errno = 0;
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EINVAL);
    assert(ds4_engram_read(&t, NULL, 0, NULL));
    uint8_t nan = 127;
    assert(pwrite(fd, &nan, 1, offset) == 1);
    bad = 0;
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EDOM);
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, STRIDE, batch) && errno == EDOM);
    assert(!ds4_engram_read_batch(&t, batch_ids, 31, STRIDE, batch) && errno == EDOM);
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    nan = 255;
    assert(pwrite(fd, &nan, 1, offset + 256) == 1);
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EDOM);
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, STRIDE, batch) && errno == EDOM);
    assert(ftruncate(fd, offset + 260) == 0);
    assert(!ds4_engram_read(&t, &bad, 1, out) && errno == EIO);
    assert(!ds4_engram_read_batch(&t, batch_ids, 1, STRIDE, batch) && errno == EIO);
    assert(!ds4_engram_read_batch(&t, batch_ids, 31, STRIDE, batch) && errno == EIO);
    free(batch_ids);
    free(batch);
    ds4_engram_table_close(&t);
    ds4_engram_table_close(&t);
    assert(!ds4_engram_table_open(&t, path, offset, 1));
    assert(!ds4_engram_table_open(&t, path, UINT64_MAX - 1, 3));
    assert(!ds4_engram_table_open(&t, path, offset, 0));
    close(fd);
    assert(unlink(path) == 0);
}

static void test_all_scaled_values(void) {
    char path[] = "/tmp/ds4-engram-values-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    assert(unlink(path) == 0);
    ds4_engram_table table = {.fd = fd, .rows = 1};
    const uint32_t row = 0;
    uint8_t raw[DS4_ENGRAM_ROW_BYTES];
    float out[DS4_ENGRAM_DIM];
    for (uint32_t code = 0; code < 256; code++) {
        memset(raw, code, DS4_ENGRAM_DIM);
        for (uint32_t scale = 0; scale < 256; scale++) {
            memset(raw + DS4_ENGRAM_DIM, scale, DS4_ENGRAM_ROW_BYTES - DS4_ENGRAM_DIM);
            assert(pwrite(fd, raw, sizeof(raw), 0) == sizeof(raw));
            const int exponent = (code >> 3) & 15;
            double value = exponent ? (1.0 + (code & 7u) / 8.0) * pow(2.0, exponent - 7) :
                                      (code & 7u) / 512.0;
            if (code & 128u) value = -value;
            float expected = (float)(value * pow(2.0, (int)scale - 127));
            uint32_t bits;
            memcpy(&bits, &expected, sizeof(bits));
            bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
            memcpy(&expected, &bits, sizeof(expected));
            const bool valid = (code & 127u) != 127u && scale != 255u && isfinite(expected);
            errno = 0;
            assert(ds4_engram_read(&table, &row, 1, out) == valid);
            if (valid) {
                for (uint32_t j = 0; j < DS4_ENGRAM_DIM; j++)
                    assert(!memcmp(out + j, &expected, sizeof(expected)));
            } else assert(errno == EDOM);
        }
    }
    close(fd);
}

static void test_reader(void) {
    char path[] = "/tmp/ds4-engram-reader-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0 && unlink(path) == 0);
    const off_t offset = (off_t)1 << 33;
    uint8_t raw[4][DS4_ENGRAM_ROW_BYTES];
    for (unsigned r = 0; r < 4; r++) {
        for (unsigned i = 0; i < DS4_ENGRAM_DIM; i++) raw[r][i] = (i + r * 7u) % 127u;
        memset(raw[r] + DS4_ENGRAM_DIM, 127 + r, 8);
    }
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    ds4_engram_table tables[2];
    uint32_t ids[2][DS4_ENGRAM_COLS];
    float expected[2][DS4_ENGRAM_COLS * DS4_ENGRAM_DIM];
    for (unsigned t = 0; t < 2; t++) {
        tables[t] = (ds4_engram_table){.fd = fd, .offset = offset + t * 2u * sizeof(raw[0]), .rows = 2};
        for (unsigned c = 0; c < DS4_ENGRAM_COLS; c++) ids[t][c] = (c + t) % 2;
        assert(ds4_engram_read(&tables[t], ids[t], DS4_ENGRAM_COLS, expected[t]));
    }
    const size_t count = 2u * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM;
    float *output[2] = {malloc((count + 1u) * sizeof(float)), malloc((count + 1u) * sizeof(float))};
    ds4_engram_reader *readers[2] = {ds4_engram_reader_create(), ds4_engram_reader_create()};
    assert(output[0] && output[1] && readers[0] && readers[1]);
    assert(!ds4_engram_reader_wait(readers[0], 0) && errno == EINVAL);
    assert(!ds4_engram_reader_wait(readers[0], 2) && errno == EINVAL);
    for (unsigned repeat = 0; repeat < 100; repeat++) {
        for (unsigned r = 0; r < 2; r++) {
            memset(output[r], 0xff, count * sizeof(float));
            output[r][count] = 123456.0f;
            assert(ds4_engram_reader_start(readers[r], tables, ids, output[r]));
        }
        for (unsigned r = 0; r < 2; r++) {
            assert(ds4_engram_reader_wait(readers[r], 0));
            assert(!memcmp(output[r], expected[0], sizeof(expected[0])));
            assert(ds4_engram_reader_wait(readers[r], 1));
            assert(!memcmp(output[r], expected, sizeof(expected)));
            assert(output[r][count] == 123456.0f);
        }
    }
    ids[1][23] = 2;
    assert(!ds4_engram_reader_start(readers[0], tables, ids, output[0]) && errno == EINVAL);
    ids[1][23] = 0;
    assert(ftruncate(fd, offset + sizeof(raw) - 1) == 0);
    assert(ds4_engram_reader_start(readers[0], tables, ids, output[0]));
    assert(ds4_engram_reader_wait(readers[0], 0));
    assert(!ds4_engram_reader_wait(readers[0], 1) && errno == EIO);
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    uint8_t bad = 127;
    assert(pwrite(fd, &bad, 1, offset) == 1);
    assert(ds4_engram_reader_start(readers[0], tables, ids, output[0]));
    assert(!ds4_engram_reader_wait(readers[0], 0) && errno == EDOM);
    assert(ds4_engram_reader_wait(readers[0], 1));
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    assert(ds4_engram_reader_start(readers[0], tables, ids, output[0]));
    assert(ds4_engram_reader_wait(readers[0], 0));
    assert(ds4_engram_reader_wait(readers[0], 1));
    assert(!memcmp(output[0], expected, sizeof(expected)));
    /* Joining on destruction is required even after an early caller failure. */
    for (unsigned r = 0; r < 2; r++) {
        assert(ds4_engram_reader_start(readers[r], tables, ids, output[r]));
        ds4_engram_reader_free(readers[r]);
        free(output[r]);
    }
    ds4_engram_reader_free(NULL);
    assert(close(fd) == 0);
}

/* IQ4_NL: expected values use the compiler's _Float16, independent of the reader's own fp16 decode. */
static const int8_t iq4nl_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static float iq4nl_expect(const uint8_t *row, int j) {
    const uint8_t *blk = row + (j / 32) * 18;
    _Float16 d;
    memcpy(&d, blk, 2);
    const int k = j % 32;
    const int q = k < 16 ? (blk[2 + k] & 15) : (blk[2 + k - 16] >> 4);
    return (float)d * (float)iq4nl_kv[q];
}
static void check_iq4nl_table(const ds4_engram_table *t, int fd, uint64_t base,
                              const uint32_t *rows, size_t n) {
    float *out = malloc(n * 256 * sizeof(float));
    assert(out && ds4_engram_read(t, rows, n, out));
    for (size_t r = 0; r < n; r++) {
        uint8_t raw[DS4_ENGRAM_IQ4NL_ROW_BYTES];
        assert(pread(fd, raw, sizeof(raw), (off_t)(base + (uint64_t)rows[r] * sizeof(raw))) == sizeof(raw));
        for (int j = 0; j < 256; j++) {
            const float e = iq4nl_expect(raw, j), g = out[r * 256 + j];
            assert(memcmp(&e, &g, sizeof(e)) == 0);
        }
    }
    /* The deduplicating batch path must give the same bytes in token order. */
    enum { TOK = 3 };
    uint32_t ids[TOK * DS4_ENGRAM_COLS];
    for (size_t i = 0; i < TOK * DS4_ENGRAM_COLS; i++) ids[i] = rows[(i * 5 + i / 7) % n];
    float *batch = malloc(sizeof(ids) / sizeof(ids[0]) * 256 * sizeof(float));
    assert(batch && ds4_engram_read_batch(t, ids, TOK, DS4_ENGRAM_COLS, batch));
    for (size_t i = 0; i < TOK * DS4_ENGRAM_COLS; i++) {
        size_t r = 0;
        while (rows[r] != ids[i]) r++;
        assert(memcmp(batch + i * 256, out + r * 256, 256 * sizeof(float)) == 0);
    }
    free(batch);
    free(out);
}
static void test_iq4nl_rows(void) {
    assert(ds4_engram_row_bytes(DS4_ENGRAM_ROW_IQ4_NL) == 144);
    assert(ds4_engram_row_bytes(DS4_ENGRAM_ROW_E4M3_E8M0) == 264);
    assert(ds4_engram_row_bytes(7) == 0);
    char path[] = "/tmp/ds4-engram-iq4-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    const uint64_t offset = (1ull << 33) + 32;
    uint8_t raw[4][144];
    const _Float16 scales[4] = {(_Float16)0.0123f, (_Float16)-3.5f, (_Float16)6.0e-8f, (_Float16)0};
    for (int r = 0; r < 4; r++) {
        for (int b = 0; b < 8; b++) {
            _Float16 d = scales[(r + b) % 4];
            memcpy(raw[r] + b * 18, &d, 2);
            for (int j = 0; j < 16; j++) raw[r][b * 18 + 2 + j] = (uint8_t)(r * 37 + b * 11 + j * 7);
        }
    }
    assert(pwrite(fd, raw, sizeof(raw), offset) == sizeof(raw));
    ds4_engram_table t;
    assert(!ds4_engram_table_open_format(&t, path, offset, 5, DS4_ENGRAM_ROW_IQ4_NL)); /* past EOF */
    assert(!ds4_engram_table_open_format(&t, path, offset, 4, 9));                      /* bad format */
    assert(ds4_engram_table_open_format(&t, path, offset, 4, DS4_ENGRAM_ROW_IQ4_NL));
    const uint32_t rows[] = {3, 0, 3, 1, 2, 0};
    check_iq4nl_table(&t, fd, offset, rows, 6);
    uint32_t bad = 4;
    float tmp[256];
    assert(!ds4_engram_read(&t, &bad, 1, tmp));
    /* A non-finite scale is rejected rather than propagated. */
    _Float16 inf = (_Float16)INFINITY;
    assert(pwrite(fd, &inf, 2, offset) == 2);
    uint32_t zero = 0;
    assert(!ds4_engram_read(&t, &zero, 1, tmp) && errno == EDOM);
    ds4_engram_table_close(&t);
    assert(close(fd) == 0 && unlink(path) == 0);
}
/* Optional: DS4_TEST_CODER_ENGRAM=/path/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf
 * DS4_TEST_CODER_ENGRAM_OFFSET=<data offset of per_layer_token_embd.weight>. */
static void test_iq4nl_real_file(void) {
    const char *path = getenv("DS4_TEST_CODER_ENGRAM"), *off = getenv("DS4_TEST_CODER_ENGRAM_OFFSET");
    if (!path || !off) {
        puts("IQ4_NL real-table check: SKIPPED (set DS4_TEST_CODER_ENGRAM and _OFFSET)");
        return;
    }
    const uint64_t base = strtoull(off, NULL, 10);
    const uint32_t total = 768022850u;
    int fd = open(path, O_RDONLY);
    assert(fd >= 0);
    ds4_engram_table t;
    assert(ds4_engram_table_open_format(&t, path, base, total, DS4_ENGRAM_ROW_IQ4_NL));
    /* First/last rows, the layer-14 table start, and rows whose byte offset straddles 4 GiB and 64 GiB. */
    const uint32_t rows[] = {0, 1, 384006167u, 384006168u, total - 1u,
                             (uint32_t)((1ull << 32) / 144), (uint32_t)((1ull << 32) / 144) + 1,
                             (uint32_t)((64ull << 30) / 144), 123456789u, 600000001u};
    check_iq4nl_table(&t, fd, base, rows, sizeof(rows) / sizeof(rows[0]));
    ds4_engram_table_close(&t);
    close(fd);
    puts("IQ4_NL real-table check: PASS");
}
int main(void) {
    test_hash();
    test_rows();
    test_all_scaled_values();
    test_reader();
    test_iq4nl_rows();
    test_iq4nl_real_file();
    puts("Engram hashes, history and bounded disk rows: PASS");
    return 0;
}
