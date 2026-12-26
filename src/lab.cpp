// Developer tool, not part of the engine: self-play inside one process.
//   lab ab <nodes> <pairs> <name=value,...> [<name=value,...>]   variant A against variant B
//   lab spsa <nodes> <pairs> <seed> <name,...|all> [name=value,...]   tunes search parameters
//   lab datagen <nodes> <seconds> <seed> <out.bin>               training samples with results
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "movegen.h"
#include "sample.h"
#include "search.h"

namespace {

struct Param { const char* name; int SearchParams::*field; int lo, hi; };
const Param PARAMS[] = {
#define X(name, value, lo, hi) {#name, &SearchParams::name, lo, hi},
    SEARCH_PARAMS(X)
#undef X
};
const int THREADS = int(std::max(1u, std::thread::hardware_concurrency()));

const Param* find(const std::string& name) {
    for (const Param& p : PARAMS) if (name == p.name) return &p;
    std::fprintf(stderr, "unknown parameter %s\n", name.c_str());
    std::exit(1);
}
SearchParams parse(const std::string& text) {
    SearchParams s;
    std::istringstream in(text);
    for (std::string item; std::getline(in, item, ',');) {
        const auto eq = item.find('=');
        if (eq != std::string::npos) s.*find(item.substr(0, eq))->field = std::atoi(item.c_str() + eq + 1);
    }
    s.rebuild();
    return s;
}

struct Players {
    Engine e[2];
    Players() { for (Engine& x : e) x.setHash(8); }
};

bool randomOpening(Position& pos, std::mt19937_64& rng, Engine& engine) {
    pos.set(Position::START_FEN);
    for (int i = 0, n = 8 + int(rng() % 2); i < n; i++) {
        MoveList ml;
        generateMoves<ALL_MOVES>(pos, ml);
        if (!ml.size) return false;
        pos.make(ml.moves[rng() % unsigned(ml.size)]);
    }
    MoveList ml;
    generateMoves<ALL_MOVES>(pos, ml);
    if (!ml.size) return false;
    Limits l;
    l.nodes = 5000;
    engine.newGame();
    return std::abs(engine.searchSync(pos, l, true).score) < 130;
}

// Returns White's result: 0, 0.5 or 1. The engines' order is [white, black].
double play(Position pos, Engine* white, Engine* black, const Limits& limits, std::vector<Sample>* samples) {
    white->newGame();
    if (black != white) black->newGame();
    int winning = 0, drawish = 0;
    for (int ply = 0; ply < 400; ply++) {
        MoveList ml;
        generateMoves<ALL_MOVES>(pos, ml);
        const bool w = pos.side() == WHITE;
        if (!ml.size) return pos.checkers() ? (w ? 0 : 1) : 0.5;
        if (pos.isDraw(0)) return 0.5;
        const SearchResult r = (w ? white : black)->searchSync(pos, limits, true);
        const int score = w ? r.score : -r.score;
        winning = score > 900 ? std::max(winning, 0) + 1 : score < -900 ? std::min(winning, 0) - 1 : 0;
        drawish = ply > 70 && std::abs(score) <= 6 ? drawish + 1 : 0;
        if (samples && !pos.checkers() && !r.best.isNoisy() && std::abs(score) < 2000) samples->push_back(pack(pos, score));
        if (std::abs(winning) >= 6) return winning > 0;
        if (drawish >= 10) return 0.5;
        pos.make(r.best);
    }
    return 0.5;
}

template <class F>
void parallel(F f) {
    std::vector<std::thread> pool;
    for (int t = 0; t < THREADS; t++) pool.emplace_back([&f, t] { f(t); });
    for (auto& t : pool) t.join();
}

// Score of A over a pair of games with the same opening: 0..2.
double pair(Players& p, const SearchParams& a, const SearchParams& b, const Limits& limits, std::mt19937_64& rng) {
    p.e[0].params = a;
    p.e[1].params = b;
    Position pos;
    while (!randomOpening(pos, rng, p.e[0])) {}
    return play(pos, &p.e[0], &p.e[1], limits, nullptr) + 1 - play(pos, &p.e[1], &p.e[0], limits, nullptr);
}

void ab(U64 nodes, int pairs, const SearchParams& a, const SearchParams& b) {
    std::atomic<int> next{0};
    std::mutex m;
    long count[5] = {};
    parallel([&](int t) {
        Players p;
        std::mt19937_64 rng(U64(std::chrono::system_clock::now().time_since_epoch().count()) + U64(t) * 7919);
        Limits l;
        l.nodes = nodes;
        while (next++ < pairs) {
            const double s = pair(p, a, b, l, rng);
            std::lock_guard lock(m);
            count[int(s * 2)]++;
        }
    });
    double n = 0, mean = 0, var = 0;
    for (int i = 0; i < 5; i++) { n += double(count[i]); mean += double(count[i]) * i / 4; }
    mean /= n;
    for (int i = 0; i < 5; i++) var += double(count[i]) * std::pow(i / 4.0 - mean, 2);
    const double se = std::sqrt(var / n / n);
    auto elo = [](double s) { s = std::min(std::max(s, 1e-4), 1 - 1e-4); return -400 * std::log10(1 / s - 1); };
    std::printf("elo %+.1f +- %.1f, score %.2f%%, pairs %ld %ld %ld %ld %ld\n", elo(mean), (elo(mean + 1.96 * se) - elo(mean - 1.96 * se)) / 2,
                mean * 100, count[0], count[1], count[2], count[3], count[4]);
}

void spsa(U64 nodes, int pairs, unsigned seed, const std::string& names, const SearchParams& base) {
    std::vector<const Param*> ps;
    if (names == "all") for (const Param& p : PARAMS) ps.push_back(&p);
    else {
        std::istringstream in(names);
        for (std::string n; std::getline(in, n, ',');) ps.push_back(find(n));
    }
    std::vector<double> theta, step;
    for (const Param* p : ps) {
        theta.push_back(base.*p->field);
        step.push_back(double(p->hi - p->lo) / 16);
    }
    std::atomic<int> next{0};
    std::mutex m;
    parallel([&](int t) {
        Players p;
        std::mt19937_64 rng(seed * 1000003ULL + unsigned(t));
        Limits l;
        l.nodes = nodes;
        for (int k; (k = next++) < pairs;) {
            const double c = std::pow(double(k + 1) / pairs, -0.101), a = std::pow((k + 1 + 0.1 * pairs) / (1.1 * pairs), -0.602);
            std::vector<int> sign(ps.size());
            SearchParams x[2] = {base, base};
            {
                std::lock_guard lock(m);
                for (std::size_t i = 0; i < ps.size(); i++) {
                    sign[i] = rng() & 1 ? 1 : -1;
                    for (int s : {0, 1}) {
                        const double v = std::clamp(theta[i] + (s ? -1 : 1) * sign[i] * c * step[i], double(ps[i]->lo), double(ps[i]->hi));
                        x[s].*ps[i]->field = int(std::floor(v + double(rng() % 1000) / 1000));
                    }
                }
            }
            x[0].rebuild();
            x[1].rebuild();
            const double result = pair(p, x[0], x[1], l, rng) - 1;
            std::lock_guard lock(m);
            for (std::size_t i = 0; i < ps.size(); i++)
                theta[i] = std::clamp(theta[i] + 0.009 * a / c * step[i] * result * sign[i] * 4, double(ps[i]->lo), double(ps[i]->hi));
            if ((k + 1) % 500 == 0 || k + 1 == pairs) {
                std::printf("%d ", k + 1);
                for (std::size_t i = 0; i < ps.size(); i++) std::printf("%s%s=%d", i ? "," : "", ps[i]->name, int(std::lround(theta[i])));
                std::printf("\n");
                std::fflush(stdout);
            }
        }
    });
}

void datagen(U64 nodes, int seconds, unsigned seed, const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::app);
    std::mutex m;
    std::size_t games = 0, total = 0;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    parallel([&](int t) {
        Engine e;
        e.setHash(8);
        std::mt19937_64 rng(seed * 1000003ULL + unsigned(t));
        Limits l;
        l.nodes = nodes;
        while (std::chrono::steady_clock::now() < end) {
            Position pos;
            if (!randomOpening(pos, rng, e)) continue;
            std::vector<Sample> samples;
            const double white = play(pos, &e, &e, l, &samples);
            for (Sample& s : samples) s.result = std::int8_t(std::lround(2 * (s.side == WHITE ? white : 1 - white)));
            std::lock_guard lock(m);
            out.write(reinterpret_cast<const char*>(samples.data()), std::streamsize(samples.size() * sizeof(Sample)));
            games++;
            total += samples.size();
        }
    });
    std::printf("%zu games, %zu samples\n", games, total);
}

}  // namespace

int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "ab" && argc >= 5) ab(U64(std::atoll(argv[2])), std::atoi(argv[3]), parse(argv[4]), parse(argc > 5 ? argv[5] : ""));
    else if (mode == "spsa" && argc >= 6)
        spsa(U64(std::atoll(argv[2])), std::atoi(argv[3]), unsigned(std::atoi(argv[4])), argv[5], parse(argc > 6 ? argv[6] : ""));
    else if (mode == "datagen" && argc == 6) datagen(U64(std::atoll(argv[2])), std::atoi(argv[3]), unsigned(std::atoi(argv[4])), argv[5]);
    else std::fprintf(stderr, "usage: lab ab | spsa | datagen (see the comment in lab.cpp)\n");
}
