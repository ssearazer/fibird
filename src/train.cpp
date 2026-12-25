// Developer tool, not part of the engine: builds the evaluation network.
//   train convert <in.jsonl | -> <out.bin>      Lichess evaluation database -> training samples
//   train fit <out.nnue> <epochs> <in.bin>...   trains and quantises the network
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "movegen.h"
#include "nnue.h"

namespace {

using namespace nnue;

struct Sample {
    U64 occupied;
    std::uint8_t pieces[16];  // one nibble per piece, in the order of the occupied squares
    std::int16_t score;       // centipawns for the side to move
    std::uint8_t side, count;
    std::uint32_t pad;
};
static_assert(sizeof(Sample) == 32);

Sample pack(const Position& pos, int whiteScore) {
    Sample s{};
    s.occupied = pos.occupied();
    for (U64 b = s.occupied; b;) {
        const Piece p = pos.at(popLsb(b));
        s.pieces[s.count / 2] |= std::uint8_t(p << (s.count % 2 * 4));
        s.count++;
    }
    s.side = std::uint8_t(pos.side());
    s.score = std::int16_t(std::clamp(pos.side() == WHITE ? whiteScore : -whiteScore, -3000, 3000));
    return s;
}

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
            std::memcpy(acc[k], w + FEATURE_BIAS, sizeof acc[k]);
            for (int i = 0; i < count; i++) {
                const int f = features[k][i] = featureIndex(view, mirrored(king[view]), piece[i], square[i]) * HIDDEN;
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
        const float target = 1 / (1 + std::exp(-float(s->score) / SCALE)), pred = 1 / (1 + std::exp(-y));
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

void fit(const std::string& path, double epochs, const std::vector<std::string>& files) {
    std::vector<Sample> data;
    for (const std::string& name : files) {
        std::ifstream in(name, std::ios::binary | std::ios::ate);
        const std::size_t n = std::size_t(in.tellg()) / sizeof(Sample), old = data.size();
        data.resize(old + n);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(data.data() + old), std::streamsize(n * sizeof(Sample)));
    }
    std::mt19937_64 rng(1);
    std::shuffle(data.begin(), data.end(), rng);
    const std::size_t batch = 16384, holdout = std::min<std::size_t>(200000, data.size() / 10), train = data.size() - holdout;
    const long steps = long(epochs * double(train) / double(batch));
    std::fprintf(stderr, "%zu samples, %ld steps\n", data.size(), steps);

    std::vector<float> w(TOTAL), m(TOTAL), v(TOTAL);
    std::normal_distribution<float> init(0, 1);
    for (int i = 0; i < FEATURE_BIAS; i++) w[std::size_t(i)] = init(rng) * 0.03f;
    for (int i = FEATURE_BIAS; i < OUTPUT; i++) w[std::size_t(i)] = 0.1f;
    for (int i = OUTPUT; i < OUTPUT_BIAS; i++) w[std::size_t(i)] = init(rng) * 0.05f;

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
    for (long step = 1, at = 0; step <= steps; step++, at += long(batch)) {
        if (std::size_t(at) + batch > train) at = 0;
        parallel(data.data() + at, batch, true);
        const double progress = double(step) / double(steps);
        const float rate = float(1e-3 * std::min(1.0, double(step) / 200) * (0.005 + 0.995 * 0.5 * (1 + std::cos(progress * 3.14159265))));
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
        if (step % 2000 == 0 || step == steps) {
            const long n = step % 2000 ? step % 2000 : 2000;
            parallel(data.data() + train, holdout, false);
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
    } else if (mode == "fit" && argc > 4)
        fit(argv[2], std::atof(argv[3]), {argv + 4, argv + argc});
    else {
        std::fprintf(stderr, "usage: train convert <in.jsonl|-> <out.bin> | train fit <out.nnue> <epochs> <in.bin>...\n");
        return 1;
    }
}
