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
constexpr int FEATURE = 0, FEATURE_BIAS = INPUTS * HIDDEN, OUTPUT = FEATURE_BIAS + HIDDEN,
              OUTPUT_BIAS = OUTPUT + BUCKETS * 2 * HIDDEN, TOTAL = OUTPUT_BIAS + BUCKETS;

struct Gradient {
    std::vector<float> g = std::vector<float>(TOTAL);
    double loss = 0;
};

void accumulate(const float* w, const Sample* s, const Sample* end, Gradient& out, bool train) {
    alignas(64) float acc[2][HIDDEN], back[2][HIDDEN];
    for (; s != end; s++) {
        int features[2][32], king[2] = {0, 0};
        Piece piece[32];
        int square[32];
        const int count = s->count;
        U64 b = s->occupied;
        for (int i = 0; i < count; i++) {
            piece[i] = Piece(s->pieces[i / 2] >> (i % 2 * 4) & 15);
            square[i] = popLsb(b);
            if (typeOf(piece[i]) == KING) king[colorOf(piece[i])] = square[i];
        }
        for (int k = 0; k < 2; k++) {
            const Color view = Color(s->side ^ k);
            const int kv = kingView(view, king[view]);
            std::memcpy(acc[k], w + FEATURE_BIAS, sizeof acc[k]);
            for (int i = 0; i < count; i++) {
                const int f = features[k][i] = featureIndex(view, kv, piece[i], square[i]) * HIDDEN;
                for (int j = 0; j < HIDDEN; j++) acc[k][j] += w[FEATURE + f + j];
            }
        }
        const int bucket = outputBucket(count);
        const float* ow = w + OUTPUT + bucket * 2 * HIDDEN;
        float y = w[OUTPUT_BIAS + bucket];
        for (int k = 0; k < 2; k++)
            for (int j = 0; j < HIDDEN; j++) {
                const float c = std::min(std::max(acc[k][j], 0.0f), 1.0f);
                y += c * c * ow[k * HIDDEN + j];
            }
        float target = 1 / (1 + std::exp(-float(s->score) / SCALE));
        if (s->result >= 0) target = 0.7f * target + 0.15f * float(s->result);
        const float pred = 1 / (1 + std::exp(-y));
        const float err = pred - target;
        out.loss += err * err;
        if (!train) continue;

        const float d = 2 * err * pred * (1 - pred);
        float* og = out.g.data() + OUTPUT + bucket * 2 * HIDDEN;
        out.g[OUTPUT_BIAS + bucket] += d;
        for (int k = 0; k < 2; k++) {
            for (int j = 0; j < HIDDEN; j++) {
                const float a = acc[k][j], c = std::min(std::max(a, 0.0f), 1.0f);
                og[k * HIDDEN + j] += d * c * c;
                back[k][j] = a > 0.0f && a < 1.0f ? 2 * d * c * ow[k * HIDDEN + j] : 0.0f;
            }
            float* bias = out.g.data() + FEATURE_BIAS;
            for (int j = 0; j < HIDDEN; j++) bias[j] += back[k][j];
            for (int i = 0; i < count; i++) {
                float* fg = out.g.data() + FEATURE + features[k][i];
                for (int j = 0; j < HIDDEN; j++) fg[j] += back[k][j];
            }
        }
    }
}

void save(const std::vector<float>& w, const std::string& path) {
    auto q = std::make_unique<Weights>();
    std::memset(q.get(), 0, sizeof(Weights));
    auto round = [](float v, int scale) { return std::int16_t(std::lround(v * float(scale))); };
    for (int i = 0; i < INPUTS * HIDDEN; i++) q->feature[i / HIDDEN][i % HIDDEN] = round(w[std::size_t(FEATURE + i)], QA);
    for (int i = 0; i < HIDDEN; i++) q->featureBias[i] = round(w[std::size_t(FEATURE_BIAS + i)], QA);
    for (int i = 0; i < BUCKETS * 2 * HIDDEN; i++)
        q->output[i / (2 * HIDDEN)][i % (2 * HIDDEN)] = round(w[std::size_t(OUTPUT + i)], QB);
    for (int i = 0; i < BUCKETS; i++)
        q->outputBias[i] = std::int32_t(std::lround(w[std::size_t(OUTPUT_BIAS + i)] * QA * QB));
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

bool readWeights(const std::string& path, std::vector<float>& w) {
    auto q = std::make_unique<Weights>();
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(q.get()), sizeof(Weights))) return false;
    for (int i = 0; i < INPUTS * HIDDEN; i++) w[std::size_t(FEATURE + i)] = float(q->feature[i / HIDDEN][i % HIDDEN]) / QA;
    for (int i = 0; i < HIDDEN; i++) w[std::size_t(FEATURE_BIAS + i)] = float(q->featureBias[i]) / QA;
    for (int i = 0; i < BUCKETS * 2 * HIDDEN; i++) w[std::size_t(OUTPUT + i)] = float(q->output[i / (2 * HIDDEN)][i % (2 * HIDDEN)]) / QB;
    for (int i = 0; i < BUCKETS; i++) w[std::size_t(OUTPUT_BIAS + i)] = float(q->outputBias[i]) / (QA * QB);
    return true;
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

    std::vector<float> w(TOTAL), m(TOTAL), v(TOTAL);
    std::normal_distribution<float> init(0, 1);
    for (int i = 0; i < FEATURE_BIAS; i++) w[std::size_t(i)] = init(rng) * 0.03f;
    for (int i = FEATURE_BIAS; i < OUTPUT; i++) w[std::size_t(i)] = 0.1f;
    for (int i = OUTPUT; i < OUTPUT_BIAS; i++) w[std::size_t(i)] = init(rng) * 0.05f;

    if (start0 != "-" && !readWeights(start0, w)) {
        std::fprintf(stderr, "cannot read %s\n", start0.c_str());
        return;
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
    std::size_t at = 0;
    for (long step = 1; step <= steps; step++, at += batch) {
        if (at + batch > data.size()) {
            at = 0;
            data = std::vector<Sample>();
            data = next.get();
            prefetch();
        }
        parallel(data.data() + at, batch, true);
        const double progress = double(step) / double(steps);
        const float rate = float(topRate * std::min(1.0, double(step) / 200) * (0.005 + 0.995 * 0.5 * (1 + std::cos(progress * 3.14159265))));
        const float c1 = float(1 / (1 - std::pow(0.9, double(step)))), c2 = float(1 / (1 - std::pow(0.999, double(step))));
        float* g0 = grads[0].g.data();
        for (int t = 1; t < threads; t++) {
            float* g = grads[std::size_t(t)].g.data();
            for (int i = 0; i < TOTAL; i++) { g0[i] += g[i]; g[i] = 0; }
            grads[0].loss += grads[std::size_t(t)].loss;
            grads[std::size_t(t)].loss = 0;
        }
        float *pw = w.data(), *pm = m.data(), *pv = v.data();
        for (int i = 0; i < TOTAL; i++) {
            const float g = g0[i] * (1.0f / float(batch));
            pm[i] = 0.9f * pm[i] + 0.1f * g;
            pv[i] = 0.999f * pv[i] + 0.001f * g * g;
            // Clipping keeps the quantised products inside 16 bits.
            pw[i] = std::min(std::max(pw[i] - rate * pm[i] * c1 / (std::sqrt(pv[i] * c2) + 1e-8f), -1.98f), 1.98f);
            g0[i] = 0;
        }
        running += grads[0].loss;
        grads[0].loss = 0;
        if (step % 4000 == 0 || step == steps) {
            const long n = step % 4000 ? step % 4000 : 4000;
            parallel(valid.data(), holdout, false);
            double loss = 0;
            for (auto& g : grads) { loss += g.loss; g.loss = 0; }
            std::fprintf(stderr, "step %ld train %.6f validation %.6f, %.0f s\n", step, running / double(n) / double(batch),
                         loss / double(holdout), std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            running = 0;
            save(w, path);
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
    else if (mode == "fit" && argc > 6) fit(argv[2], argv[3], std::atof(argv[4]), std::atof(argv[5]), {argv + 6, argv + argc});
    else {
        std::fprintf(stderr, "usage: train convert | shuffle | fit (see the comment in train.cpp)\n");
        return 1;
    }
}
