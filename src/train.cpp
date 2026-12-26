// Developer tool, not part of the engine: builds the evaluation network.
//   train convert <in.jsonl | -> <out.bin>      Lichess evaluation database -> training samples
//   train shuffle <prefix> <shards> <in.bin>...                 mixes samples into shards
//   train fit <out.nnue> <start.nnue | -> <epochs> <rate> <in.bin>...   trains and quantises
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include "movegen.h"
#include "nnue.h"
#include "sample.h"

namespace {

using namespace nnue;

// The database writes castling as "king takes own rook".
Move parseMove(const Position& pos, std::string uci) {
    if (uci.size() >= 4) {
        const int from = (uci[1] - '1') * 8 + uci[0] - 'a', to = (uci[3] - '1') * 8 + uci[2] - 'a';
        if (from < 0 || from > 63 || to < 0 || to > 63) return Move{};
        if (typeOf(pos.at(from)) == KING && pos.at(to) == makePiece(pos.side(), ROOK)) uci[2] = to > from ? 'g' : 'c';
    }
    return pos.parseUci(uci);
}

void convert(std::istream& in, std::ostream& out) {
    struct Line { std::string first, moves; int depth, score; };
    std::string text;
    std::vector<Line> lines;
    std::vector<Sample> batch;
    std::size_t total = 0, read = 0;

    auto addIfQuiet = [&](const Position& pos, Move next, int score) {
        if (next && !next.isNoisy() && !pos.checkers()) batch.push_back(pack(pos, score));
    };
    while (std::getline(in, text)) {
        read++;
        std::size_t p = text.find("\"fen\":\"");
        if (p == std::string::npos) continue;
        p += 7;
        std::size_t end = text.find('"', p);
        if (end == std::string::npos) continue;
        Position root;
        if (!root.set(text.substr(p, end - p) + " 0 1")) continue;

        // Keep the deepest score for every first move.
        lines.clear();
        int rootDepth = -1, rootLine = -1;
        for (std::size_t block = text.find("\"pvs\":[", end); block != std::string::npos;) {
            const std::size_t close = text.find("],\"knodes\"", block), dp = text.find("\"depth\":", block);
            if (close == std::string::npos || dp == std::string::npos) break;
            const int depth = std::atoi(text.c_str() + dp + 8);
            bool firstPv = true;
            for (std::size_t a = text.find('{', block); a != std::string::npos && a < close; a = text.find('{', a + 1)) {
                const std::size_t z = text.find('}', a), cp = text.find("\"cp\":", a), mate = text.find("\"mate\":", a);
                const std::size_t ln = text.find("\"line\":\"", a);
                if (z == std::string::npos || ln == std::string::npos || ln > z) break;
                Line l;
                l.depth = depth;
                if (cp < z) l.score = std::atoi(text.c_str() + cp + 5);
                else if (mate < z) l.score = std::atoi(text.c_str() + mate + 7) > 0 ? 3000 : -3000;
                else continue;
                l.moves = text.substr(ln + 8, text.find('"', ln + 8) - ln - 8);
                l.first = l.moves.substr(0, l.moves.find(' '));
                auto same = std::find_if(lines.begin(), lines.end(), [&](const Line& o) { return o.first == l.first; });
                if (same == lines.end()) { lines.push_back(l); same = lines.end() - 1; }
                else if (same->depth < l.depth) *same = l;
                if (firstPv && depth > rootDepth) { rootDepth = depth; rootLine = int(same - lines.begin()); }
                firstPv = false;
            }
            block = text.find("\"pvs\":[", close);
        }
        if (rootLine < 0 || rootDepth < 10) continue;
        for (std::size_t i = 0; i < lines.size(); i++) {
            Position pos = root;
            std::istringstream moves(lines[i].moves);
            std::string uci;
            for (int ply = 0; moves >> uci && ply < 6; ply++) {
                const Move m = parseMove(pos, uci);
                if (!m) break;
                // The root, the position after each candidate move, and one deeper in the main line.
                if ((ply == 0 && int(i) == rootLine) || (ply == 1 && lines[i].depth >= 10) || (ply == 5 && int(i) == rootLine))
                    addIfQuiet(pos, m, lines[i].score);
                pos.make(m);
            }
        }
        if (batch.size() > 100000) {
            out.write(reinterpret_cast<const char*>(batch.data()), std::streamsize(batch.size() * sizeof(Sample)));
            total += batch.size();
            batch.clear();
        }
    }
    out.write(reinterpret_cast<const char*>(batch.data()), std::streamsize(batch.size() * sizeof(Sample)));
    std::fprintf(stderr, "%zu records, %zu samples\n", read, total + batch.size());
}

// Floating-point network. All parameters live in one array for the optimiser.
constexpr int HALF = HIDDEN / 2;
constexpr int FEATURE = 0, FEATURE_BIAS = INPUTS * HIDDEN, W1 = FEATURE_BIAS + HIDDEN, B1 = W1 + BUCKETS * L2 * L1,
              W2 = B1 + BUCKETS * L2, B2 = W2 + BUCKETS * 2 * L2 * L3, W3 = B2 + BUCKETS * L3, B3 = W3 + BUCKETS * L3,
              TOTAL = B3 + BUCKETS;

template <class T>
struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U> Aligned(const Aligned<U>&) {}
    T* allocate(std::size_t n) {
        const std::size_t page = 2 << 20, bytes = (n * sizeof(T) + page - 1) / page * page;
        void* p = std::aligned_alloc(page, bytes);
#ifdef MADV_HUGEPAGE
        madvise(p, bytes, MADV_HUGEPAGE);
#endif
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { std::free(p); }
    bool operator==(const Aligned&) const { return true; }
};
using Floats = std::vector<float, Aligned<float>>;

struct Gradient {
    Floats g = Floats(TOTAL);
    double loss = 0;
};

float gameWeight = 0.3f;  // share of the game result in the target

float sparsity = 0;  // penalty on active inputs of the first dense layer: zeros are skipped by the engine

// Expected result for a training score, the win/draw/loss model used by the data's authors.
float expectation(float score) {
    auto sigmoid = [](float x) { return 1 / (1 + std::exp(-x)); };
    return 0.5f * (1 + sigmoid((score - 289) / 380) - sigmoid((-score - 289) / 380));
}

// Feature weights are stored in blocks of neurons, [block][input][BLOCK], and samples are processed in small
// groups one block at a time: a block's weights and gradients fit in the L2 cache, which is several times faster.
constexpr int BLOCK = 64, GROUP = 512;
constexpr int featureAt(int input, int neuron) { return FEATURE + (neuron / BLOCK * INPUTS + input) * BLOCK + neuron % BLOCK; }

struct Scratch {
    alignas(64) float acc[HIDDEN / BLOCK][GROUP][2][BLOCK], back[HIDDEN / BLOCK][GROUP][2][BLOCK];
    alignas(64) float x[GROUP][L1], dx[GROUP][L1], c0[GROUP][L1], c1[GROUP][L1], m0[GROUP][L1], m1[GROUP][L1], dz[GROUP][L2];
    int input[GROUP][2][32], count[GROUP];
};

// The sum of the rows of one block, kept in registers. GCC's own loop nest is several times slower here.
using Lane = float __attribute__((vector_size(64)));
constexpr int LANES = BLOCK / 16;
inline Lane* lanes(float* p) { return reinterpret_cast<Lane*>(p); }
inline const Lane* lanes(const float* p) { return reinterpret_cast<const Lane*>(p); }

void sumRows(float* out, const float* bias, const float* base, const int* rows, int n) {
    Lane a[LANES];
#pragma GCC unroll 16
    for (int l = 0; l < LANES; l++) a[l] = lanes(bias)[l];
    for (int i = 0; i < n; i++) {
        const Lane* f = lanes(base + rows[i]);
        if (i + 4 < n) __builtin_prefetch(base + rows[i + 4]), __builtin_prefetch(base + rows[i + 4] + 64);
#pragma GCC unroll 16
        for (int l = 0; l < LANES; l++) a[l] += f[l];
    }
#pragma GCC unroll 16
    for (int l = 0; l < LANES; l++) lanes(out)[l] = a[l];
}

void addRow(float* bias, float* base, const float* row, const int* rows, int n) {
    Lane v[LANES];
#pragma GCC unroll 16
    for (int l = 0; l < LANES; l++) lanes(bias)[l] += v[l] = lanes(row)[l];
    for (int i = 0; i < n; i++) {
        Lane* f = lanes(base + rows[i]);
        if (i + 4 < n) __builtin_prefetch(base + rows[i + 4], 1), __builtin_prefetch(base + rows[i + 4] + 64, 1);
#pragma GCC unroll 16
        for (int l = 0; l < LANES; l++) f[l] += v[l];
    }
}

void accumulate(const float* w, const Sample* s, const Sample* end, Gradient& out, bool train) {
    static thread_local auto scratch = std::make_unique<Scratch>();
    Scratch& t = *scratch;
    alignas(64) float z[L2], h[2 * L2], y[L3], dy[L3], dh[2 * L2];
    float* const g = out.g.data();
    constexpr int BLOCKS = HIDDEN / BLOCK, HB = BLOCKS / 2;
    for (; s != end;) {
        const int n = int(std::min<std::ptrdiff_t>(GROUP, end - s));
        for (int e = 0; e < n; e++) {
            const Sample& q = s[e];
            int king[2] = {0, 0}, square[32];
            Piece piece[32];
            U64 b = q.occupied;
            for (int i = 0; i < q.count; i++) {
                piece[i] = Piece(q.pieces[i / 2] >> (i % 2 * 4) & 15);
                square[i] = popLsb(b);
                if (typeOf(piece[i]) == KING) king[colorOf(piece[i])] = square[i];
            }
            t.count[e] = q.count;
            for (int k = 0; k < 2; k++) {
                const Color view = Color(q.side ^ k);
                const int kv = kingView(view, king[view]);
                for (int i = 0; i < q.count; i++) t.input[e][k][i] = featureIndex(view, kv, piece[i], square[i]) * BLOCK;
            }
        }
        for (int b = 0; b < BLOCKS; b++) {
            const float *base = w + FEATURE + b * INPUTS * BLOCK, *bias = w + FEATURE_BIAS + b * BLOCK;
            for (int e = 0; e < n; e++)
                for (int k = 0; k < 2; k++) {
                    sumRows(t.acc[b][e][k], bias, base, t.input[e][k], t.count[e]);
                }
        }
        for (int e = 0; e < n; e++) {
            const Sample& q = s[e];
            float *x = t.x[e], *c0 = t.c0[e], *c1 = t.c1[e], *m0 = t.m0[e], *m1 = t.m1[e], *dz = t.dz[e];
            // c0, c1: the two clipped halves; m0, m1: where their gradient passes.
            for (int k = 0; k < 2; k++)
                for (int b = 0; b < HB; b++) {
                    const float *p = t.acc[b][e][k], *r = t.acc[b + HB][e][k];
                    const int at = (k * HB + b) * BLOCK;
                    for (int j = 0; j < BLOCK; j++) {
                        c0[at + j] = std::min(std::max(p[j], 0.0f), 1.0f);
                        c1[at + j] = std::min(std::max(r[j], 0.0f), 1.0f);
                        m0[at + j] = p[j] > 0 && p[j] < 1 ? 1.0f : 0.0f;
                        m1[at + j] = r[j] > 0 && r[j] < 1 ? 1.0f : 0.0f;
                        x[at + j] = c0[at + j] * c1[at + j];
                    }
                }
            const int bucket = outputBucket(q.count);
            const float *w1 = w + W1 + bucket * L2 * L1, *w2 = w + W2 + bucket * 2 * L2 * L3, *w3 = w + W3 + bucket * L3;
            for (int i = 0; i < L2; i++) {
                float sum = w[B1 + bucket * L2 + i];
                const float* r = w1 + i * L1;
                for (int j = 0; j < L1; j++) sum += r[j] * x[j];
                z[i] = sum;
                h[i] = std::min(std::max(sum, 0.0f), 1.0f);
                h[L2 + i] = std::min(sum * sum, 1.0f);
            }
            for (int j = 0; j < L3; j++) y[j] = w[B2 + bucket * L3 + j];
            for (int i = 0; i < 2 * L2; i++)
                for (int j = 0; j < L3; j++) y[j] += h[i] * w2[i * L3 + j];
            float value = w[B3 + bucket];
            for (int j = 0; j < L3; j++) value += std::min(std::max(y[j], 0.0f), 1.0f) * w3[j];

            float target = expectation(float(q.score));
            if (q.result >= 0) target = (1 - gameWeight) * target + gameWeight * 0.5f * float(q.result);
            const float pred = 1 / (1 + std::exp(-value)), err = pred - target;
            out.loss += err * err;
            if (!train) continue;

            const float d = 2 * err * pred * (1 - pred);
            g[B3 + bucket] += d;
            for (int j = 0; j < L3; j++) {
                g[W3 + bucket * L3 + j] += d * std::min(std::max(y[j], 0.0f), 1.0f);
                dy[j] = y[j] > 0 && y[j] < 1 ? d * w3[j] : 0.0f;
                g[B2 + bucket * L3 + j] += dy[j];
            }
            for (int i = 0; i < 2 * L2; i++) {
                float sum = 0;
                float* r = g + W2 + (bucket * 2 * L2 + i) * L3;
                for (int j = 0; j < L3; j++) {
                    r[j] += dy[j] * h[i];
                    sum += dy[j] * w2[i * L3 + j];
                }
                dh[i] = sum;
            }
            for (int i = 0; i < L2; i++) {
                dz[i] = (z[i] > 0 && z[i] < 1 ? dh[i] : 0.0f) + (z[i] > -1 && z[i] < 1 ? 2 * z[i] * dh[L2 + i] : 0.0f);
                g[B1 + bucket * L2 + i] += dz[i];
            }
        }
        if (!train) {
            s += n;
            continue;
        }
        // First dense layer backwards for all samples of a bucket together, a few vectors at a time.
        for (int bucket = 0; bucket < BUCKETS; bucket++) {
            int list[GROUP], size = 0;
            for (int e = 0; e < n; e++)
                if (outputBucket(t.count[e]) == bucket) list[size++] = e;
            if (!size) continue;
            const float* w1 = w + W1 + bucket * L2 * L1;
            float* g1 = g + W1 + bucket * L2 * L1;
            constexpr int T = 4;
            for (int at = 0; at < L1; at += 16 * T) {
                for (int i = 0; i < L2; i++) {
                    Lane a[T];
#pragma GCC unroll 4
                    for (int l = 0; l < T; l++) a[l] = lanes(g1 + i * L1 + at)[l];
                    for (int q = 0; q < size; q++) {
                        const float v = t.dz[list[q]][i];
#pragma GCC unroll 4
                        for (int l = 0; l < T; l++) a[l] += lanes(t.x[list[q]] + at)[l] * v;
                    }
#pragma GCC unroll 4
                    for (int l = 0; l < T; l++) lanes(g1 + i * L1 + at)[l] = a[l];
                }
                for (int q = 0; q < size; q++) {
                    Lane a[T] = {};
                    for (int i = 0; i < L2; i++) {
                        const float v = t.dz[list[q]][i];
#pragma GCC unroll 4
                        for (int l = 0; l < T; l++) a[l] += lanes(w1 + i * L1 + at)[l] * v;
                    }
#pragma GCC unroll 4
                    for (int l = 0; l < T; l++) lanes(t.dx[list[q]] + at)[l] = a[l] + sparsity;
                }
            }
        }
        for (int e = 0; e < n; e++) {
            const float *dx = t.dx[e], *c0 = t.c0[e], *c1 = t.c1[e], *m0 = t.m0[e], *m1 = t.m1[e];
            for (int k = 0; k < 2; k++)
                for (int b = 0; b < HB; b++) {
                    const int at = (k * HB + b) * BLOCK;
                    float *p = t.back[b][e][k], *r = t.back[b + HB][e][k];
                    for (int j = 0; j < BLOCK; j++) {
                        p[j] = dx[at + j] * c1[at + j] * m0[at + j];
                        r[j] = dx[at + j] * c0[at + j] * m1[at + j];
                    }
                }
        }
        for (int b = 0; b < BLOCKS; b++) {
                float *base = g + FEATURE + b * INPUTS * BLOCK, *bias = g + FEATURE_BIAS + b * BLOCK;
                for (int e = 0; e < n; e++)
                    for (int k = 0; k < 2; k++) {
                        addRow(bias, base, t.back[b][e][k], t.input[e][k], t.count[e]);
                    }
            }
        s += n;
    }
}

// The optimiser's exact state, to continue a run later.
void saveFloat(const Floats& w, const std::string& path) {
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size() * sizeof(float)));
}
bool readWeights(const std::string& path, Floats& w) {
    std::ifstream in(path, std::ios::binary);
    return bool(in.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size() * sizeof(float))));
}

float outputScale = 400;

void save(const Floats& w, const std::string& path) {
    auto q = std::make_unique<Weights>();
    std::memset(static_cast<void*>(q.get()), 0, sizeof(Weights));
    for (int i = 0; i < INPUTS * HIDDEN; i++) q->feature[i / HIDDEN][i % HIDDEN] = std::int16_t(std::lround(w[std::size_t(featureAt(i / HIDDEN, i % HIDDEN))] * QA));
    for (int i = 0; i < HIDDEN; i++) q->featureBias[i] = std::int16_t(std::lround(w[std::size_t(FEATURE_BIAS + i)] * QA));
    for (int b = 0; b < BUCKETS; b++) {
        for (int i = 0; i < L2; i++) {
            for (int j = 0; j < L1; j++)
                q->w1[b][j / 4][i][j % 4] = std::int8_t(std::lround(w[std::size_t(W1 + (b * L2 + i) * L1 + j)] * QW));
            // The engine adds two byte products before widening, which needs |a| + |b| <= 129 in every pair.
            for (int j = 0; j < L1; j += 2) {
                std::int8_t* pair = &q->w1[b][j / 4][i][j % 4];
                const int size = std::abs(pair[0]) + std::abs(pair[1]);
                if (size > 129) for (int k : {0, 1}) pair[k] = std::int8_t(pair[k] * 129 / size);
            }
            q->b1[b][i] = std::int32_t(std::lround(w[std::size_t(B1 + b * L2 + i)] * QX * QW));
        }
        std::memcpy(q->w2[b], &w[std::size_t(W2 + b * 2 * L2 * L3)], sizeof q->w2[b]);
        std::memcpy(q->b2[b], &w[std::size_t(B2 + b * L3)], sizeof q->b2[b]);
        std::memcpy(q->w3[b], &w[std::size_t(W3 + b * L3)], sizeof q->w3[b]);
        q->b3[b] = w[std::size_t(B3 + b)];
    }
    q->scale = outputScale;
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(q.get()), sizeof(Weights));
}

std::size_t samplesIn(const std::string& name) {
    std::ifstream in(name, std::ios::binary | std::ios::ate);
    return in ? std::size_t(in.tellg()) / sizeof(Sample) : 0;
}

std::vector<Sample> load(const std::string& name, unsigned seed) {
    std::vector<Sample> data(samplesIn(name));
    std::ifstream(name, std::ios::binary).read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size() * sizeof(Sample)));
    std::mt19937_64 rng(seed);
    std::shuffle(data.begin(), data.end(), rng);
    return data;
}

// Deals samples at random into shards that fit in memory one at a time.
void shuffle(const std::string& prefix, int shards, const std::vector<std::string>& files) {
    std::vector<std::ofstream> out;
    for (int i = 0; i < shards; i++) out.emplace_back(prefix + std::to_string(i) + ".bin", std::ios::binary);
    std::mt19937_64 rng(3);
    std::vector<Sample> buffer(1 << 20);
    std::vector<std::vector<Sample>> part(static_cast<std::size_t>(shards));
    for (const std::string& name : files) {
        std::ifstream in(name, std::ios::binary);
        while (in.read(reinterpret_cast<char*>(buffer.data()), std::streamsize(buffer.size() * sizeof(Sample))) || in.gcount()) {
            const std::size_t n = std::size_t(in.gcount()) / sizeof(Sample);
            for (std::size_t i = 0; i < n; i++) part[rng() % part.size()].push_back(buffer[i]);
            for (std::size_t s = 0; s < part.size(); s++) {
                out[s].write(reinterpret_cast<const char*>(part[s].data()), std::streamsize(part[s].size() * sizeof(Sample)));
                part[s].clear();
            }
        }
    }
}

// `start` is "-" for a new network, otherwise a network to continue from.
void fit(const std::string& path, const std::string& start0, double epochs, double topRate, const std::vector<std::string>& files) {
    std::size_t all = 0, shard = 0;
    for (const std::string& f : files) all += samplesIn(f);
    std::vector<Sample> data = load(files[0], 1), valid;
    const std::size_t batch = 16384, holdout = std::min<std::size_t>(200000, data.size() / 10);
    valid.assign(data.end() - std::ptrdiff_t(holdout), data.end());
    if (files.size() > 1 || holdout < data.size()) data.resize(data.size() - holdout);
    const long steps = long(epochs * double(all) / double(batch));
    std::fprintf(stderr, "%zu samples, %ld steps\n", all, steps);
    std::mt19937_64 rng(1);
    std::future<std::vector<Sample>> next;
    auto prefetch = [&] {
        const std::size_t i = ++shard;
        next = std::async(std::launch::async, [&files, i, holdout] {
            // The held-out samples sit at the end of the first file's fixed first shuffle.
            std::vector<Sample> d = load(files[i % files.size()], 1);
            if (i % files.size() == 0) d.resize(d.size() - holdout);
            std::mt19937_64 r(i + 100);
            std::shuffle(d.begin(), d.end(), r);
            return d;
        });
    };
    prefetch();

    Floats w(TOTAL), m(TOTAL), v(TOTAL);
    std::normal_distribution<float> normal(0, 1);
    auto fill = [&](int from, int to, float mean, float dev) {
        for (int i = from; i < to; i++) w[std::size_t(i)] = mean + dev * normal(rng);
    };
    fill(FEATURE, FEATURE_BIAS, 0, 0.05f);
    fill(FEATURE_BIAS, W1, 0.25f, 0.02f);
    fill(W1, B1, 0, 0.06f);
    fill(B1, W2, 0.1f, 0.02f);
    fill(W2, B2, 0, 0.18f);
    fill(B2, W3, 0.1f, 0.02f);
    fill(W3, B3, 0, 0.18f);
    if (start0 != "-" && !readWeights(start0, w)) {
        std::fprintf(stderr, "cannot read %s\n", start0.c_str());
        return;
    }

    // A checkpoint next to the output file holds the whole state, so that an interrupted run goes on by itself.
    struct State { long step = 0; std::size_t shard = 0, at = 0; } state;
    const std::string checkpoint = path + ".ckpt";
    std::size_t current = 0;  // index of the shard in use
    auto saveState = [&](long step, std::size_t position) {
        state = {step, current, position};
        {
            std::ofstream out(checkpoint + ".tmp", std::ios::binary);
            out.write(reinterpret_cast<const char*>(&state), sizeof state);
            for (const Floats* f : {&w, &m, &v}) out.write(reinterpret_cast<const char*>(f->data()), std::streamsize(f->size() * sizeof(float)));
        }
        std::rename((checkpoint + ".tmp").c_str(), checkpoint.c_str());
    };
    if (std::ifstream in(checkpoint, std::ios::binary); in.read(reinterpret_cast<char*>(&state), sizeof state)) {
        for (Floats* f : {&w, &m, &v}) in.read(reinterpret_cast<char*>(f->data()), std::streamsize(f->size() * sizeof(float)));
        std::fprintf(stderr, "resumed at step %ld\n", state.step);
        if (state.shard) {
            next.get();
            shard = state.shard - 1;
            prefetch();
            data = std::vector<Sample>();
            data = next.get();
            current = state.shard;
            prefetch();
        }
    }

    const int threads = int(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<Gradient> grads(static_cast<std::size_t>(threads));
    auto parallel = [&](const Sample* first, std::size_t n, bool learn) {
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; t++)
            pool.emplace_back([&, t] {
                accumulate(w.data(), first + n * std::size_t(t) / std::size_t(threads),
                           first + n * std::size_t(t + 1) / std::size_t(threads), grads[std::size_t(t)], learn);
            });
        for (auto& t : pool) t.join();
    };
    double running = 0;
    const auto start = std::chrono::steady_clock::now();
    std::size_t at = state.at;
    for (long step = state.step + 1; step <= steps; step++, at += batch) {
        if (at + batch > data.size()) {
            at = 0;
            data = std::vector<Sample>();
            data = next.get();
            current++;
            prefetch();
        }
        parallel(data.data() + at, batch, true);
        const double progress = double(step) / double(steps);
        const float rate = float(topRate * std::min(1.0, double(step) / 200) * (0.005 + 0.995 * 0.5 * (1 + std::cos(progress * 3.14159265))));
        const float c1 = float(1 / (1 - std::pow(0.9, double(step)))), c2 = float(1 / (1 - std::pow(0.999, double(step))));
        for (int t = 1; t < threads; t++) {
            grads[0].loss += grads[std::size_t(t)].loss;
            grads[std::size_t(t)].loss = 0;
        }
        std::vector<std::thread> pool;
        for (int part = 0; part < threads; part++)
            pool.emplace_back([&, part] {
                const int from = int(long(TOTAL) * part / threads), to = int(long(TOTAL) * (part + 1) / threads);
                float *g0 = grads[0].g.data(), *pw = w.data(), *pm = m.data(), *pv = v.data();
                for (int t = 1; t < threads; t++) {
                    float* g = grads[std::size_t(t)].g.data();
                    for (int i = from; i < to; i++) { g0[i] += g[i]; g[i] = 0; }
                }
                auto update = [&](int begin, int end, float limit) {
                    for (int i = begin; i < end; i++) {
                        const float g = g0[i] * (1.0f / float(batch));
                        pm[i] = 0.9f * pm[i] + 0.1f * g;
                        pv[i] = 0.999f * pv[i] + 0.001f * g * g;
                        // Clipping keeps the quantised weights inside their integer types.
                        pw[i] = std::min(std::max(pw[i] - rate * pm[i] * c1 / (std::sqrt(pv[i] * c2) + 1e-8f), -limit), limit);
                        g0[i] = 0;
                    }
                };
                update(from, std::min(to, W2), 1.98f);
                update(std::max(from, W2), to, 16.0f);
            });
        for (auto& t : pool) t.join();
        running += grads[0].loss;
        grads[0].loss = 0;
        if (step % 1000 == 0) saveState(step, at + batch);
        if (step % 4000 == 0 || step == steps) {
            const long n = step % 4000 ? step % 4000 : 4000;
            parallel(valid.data(), holdout, false);
            double loss = 0;
            for (auto& g : grads) { loss += g.loss; g.loss = 0; }
            std::fprintf(stderr, "step %ld train %.6f validation %.6f, %.0f s\n", step, running / double(n) / double(batch),
                         loss / double(holdout), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            running = 0;
            save(w, path);
            saveFloat(w, path + ".float");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    std::ios::sync_with_stdio(false);
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "convert" && argc == 4) {
        std::ofstream out(argv[3], std::ios::binary);
        if (std::string(argv[2]) == "-") convert(std::cin, out);
        else {
            std::ifstream in(argv[2]);
            convert(in, out);
        }
    } else if (mode == "shuffle" && argc > 4) shuffle(argv[2], std::atoi(argv[3]), {argv + 4, argv + argc});
    else if (mode == "fit" && argc > 6) {
        if (const char* e = std::getenv("GAME")) gameWeight = float(std::atof(e));
        if (const char* e = std::getenv("SPARSE")) sparsity = float(std::atof(e));
        if (const char* e = std::getenv("SCALE")) outputScale = float(std::atof(e));
        fit(argv[2], argv[3], std::atof(argv[4]), std::atof(argv[5]), {argv + 6, argv + argc});
    }
    else {
        std::fprintf(stderr, "usage: train convert | shuffle | fit (see the comment in train.cpp)\n");
        return 1;
    }
}
