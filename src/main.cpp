#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include "book.h"
#include "movegen.h"
#include "nnue.h"
#include "search.h"

#ifndef VERSION
#define VERSION "3.0.1"
#endif

namespace {

#ifdef __EMSCRIPTEN__
constexpr int DEFAULT_HASH_MB = 16, MAX_HASH_MB = 512, MAX_THREADS = 1;
#else
constexpr int DEFAULT_HASH_MB = 64, MAX_HASH_MB = 65536, MAX_THREADS = 256;
#endif

const char* const BENCH_FENS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 2 9",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "2r3k1/1p3pp1/p2qp2p/3p4/3P4/1P1QPN2/P4PPP/2R3K1 b - - 0 24",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/1p1k4/p1p2p1p/P1P2P1P/1P1K4/8/8 w - - 0 1",
    "4r1k1/5ppp/p1p5/1p1n4/3P4/P1N2P2/1P4PP/2R3K1 w - - 1 27",
};

Book book;
bool ownBook = true, bestBookMove = false;
int bookDepth = 20;           // full moves from the start of the game
std::string bookPath = "crowply.bin";

// The book lies next to the executable; an absolute path or one relative to the current folder works too.
std::string programFolder;
void loadBook() {
    if (book.load(bookPath) || book.load(programFolder + bookPath)) return;
    if (bookPath != "crowply.bin") std::printf("info string cannot read book %s\n", bookPath.c_str());
}

int toInt(const std::string& s, int fallback) {
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    return end == s.c_str() ? fallback : int(std::clamp(v, -1000000000L, 1000000000L));
}

void bench(Engine& engine, int depth) {
    U64 nodes = 0;
    const auto start = std::chrono::steady_clock::now();
    for (const char* fen : BENCH_FENS) {
        Position pos;
        pos.set(fen);
        engine.newGame();
        Limits limits;
        limits.depth = depth;
        nodes += engine.searchSync(pos, limits, true).nodes;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("%llu nodes %.0f nps\n", static_cast<unsigned long long>(nodes), double(nodes) / sec);
}

void divide(Position& pos, int depth) {
    MoveList ml;
    generateMoves<ALL_MOVES>(pos, ml);
    U64 total = 0;
    for (Move m : ml) {
        pos.make(m);
        const U64 n = perft(pos, depth - 1);
        pos.unmake(m);
        total += n;
        std::printf("%s: %llu\n", pos.moveToUci(m).c_str(), static_cast<unsigned long long>(n));
    }
    std::printf("\nNodes searched: %llu\n", static_cast<unsigned long long>(total));
}

void setPosition(Position& pos, std::istringstream& in) {
    std::string token, fen;
    in >> token;
    if (token == "startpos") {
        fen = Position::START_FEN;
        in >> token;
    } else if (token == "fen") {
        while (in >> token && token != "moves") fen += token + ' ';
    } else
        return;
    if (!pos.set(fen)) {
        std::printf("info string invalid FEN\n");
        return;
    }
    if (token != "moves") return;
    while (in >> token) {
        const Move m = pos.parseUci(token);
        if (!m) {
            std::printf("info string illegal move %s\n", token.c_str());
            return;
        }
        pos.make(m);
    }
}

void go(Engine& engine, Position& pos, std::istringstream& in) {
    Limits l;
    std::string token;
    while (in >> token) {
        if (token == "wtime") in >> l.time[WHITE], l.time[WHITE] = std::max<std::int64_t>(l.time[WHITE], 0);
        else if (token == "btime") in >> l.time[BLACK], l.time[BLACK] = std::max<std::int64_t>(l.time[BLACK], 0);
        else if (token == "winc") in >> l.inc[WHITE];
        else if (token == "binc") in >> l.inc[BLACK];
        else if (token == "movestogo") in >> l.movestogo;
        else if (token == "movetime") in >> l.movetime;
        else if (token == "nodes") in >> l.nodes;
        else if (token == "depth") in >> l.depth;
        else if (token == "infinite") l.infinite = true;
        else if (token == "ponder") l.ponder = true;
        else if (token == "mate") { in >> l.depth; l.depth = 2 * l.depth; }
        else if (token == "perft") {
            int depth = 1;
            in >> depth;
            divide(pos, std::max(depth, 1));
            return;
        } else if (const Move m = pos.parseUci(token))
            l.searchMoves.push_back(m);
    }
    l.depth = std::max(l.depth, 1);
    // The book answers only in timed games: analysis, fixed nodes and fixed depth always search.
    const bool game = !l.infinite && !l.ponder && !l.nodes && l.depth >= MAX_PLY - 1 && l.searchMoves.empty() && engine.multiPv == 1 &&
                      (l.movetime >= 0 || l.time[pos.side()] >= 0);
    if (game && ownBook && pos.moveNumber() <= bookDepth)
        if (const Move m = book.probe(pos, bestBookMove)) {
            const std::string uci = pos.moveToUci(m);
            std::printf("info depth 1 score cp %d nodes 0 time 0 pv %s\ninfo string book move\nbestmove %s\n", evaluate(pos), uci.c_str(), uci.c_str());
            return;
        }
    engine.start(pos, l);
}

void setOption(Engine& engine, std::istringstream& in) {
    std::string token, name, value;
    in >> token;
    while (in >> token && token != "value") name += (name.empty() ? "" : " ") + token;
    std::getline(in >> std::ws, value);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) value.pop_back();
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    engine.wait();
    if (name == "hash") {
        if (!engine.setHash(std::clamp(toInt(value, 64), 1, MAX_HASH_MB)))
            std::printf("info string not enough memory, using a smaller hash\n");
    } else if (name == "threads") engine.setThreads(std::clamp(toInt(value, 1), 1, MAX_THREADS));
    else if (name == "multipv") engine.multiPv = std::clamp(toInt(value, 1), 1, 256);
    else if (name == "move overhead") engine.moveOverhead = std::clamp(toInt(value, 30), 0, 5000);
    else if (name == "clear hash") engine.newGame();
    else if (name == "ownbook") ownBook = value != "false";
    else if (name == "best book move") bestBookMove = value == "true";
    else if (name == "book depth") bookDepth = std::clamp(toInt(value, 20), 0, 100);
    else if (name == "bookfile") { bookPath = value; loadBook(); }
#ifdef TUNE
#define X(id, value_, lo, hi) \
    else if (token = #id, std::transform(token.begin(), token.end(), token.begin(), [](unsigned char c) { return char(std::tolower(c)); }), name == token) { \
        engine.params.id = toInt(value, value_); engine.params.rebuild(); }
    SEARCH_PARAMS(X)
#undef X
#endif
    else if (name != "ponder") std::printf("info string unknown option %s\n", name.c_str());
}


// Runs one UCI command. Returns false on "quit".
bool execute(Engine& engine, Position& pos, const std::string& line) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "uci") {
        std::printf(
            "id name Crowply " VERSION "\nid author Crowply\n"
            "option name Hash type spin default %d min 1 max %d\n"
            "option name Threads type spin default 1 min 1 max %d\n"
            "option name MultiPV type spin default 1 min 1 max 256\n"
            "option name Move Overhead type spin default 30 min 0 max 5000\n"
            "option name Ponder type check default false\n"
            "option name OwnBook type check default true\n"
            "option name BookFile type string default crowply.bin\n"
            "option name Book Depth type spin default 20 min 0 max 100\n"
            "option name Best Book Move type check default false\n"
            "option name Clear Hash type button\n%suciok\n",
            DEFAULT_HASH_MB, MAX_HASH_MB, MAX_THREADS,
            book.size() ? ("info string opening book: " + std::to_string(book.size()) + " moves\n").c_str() : "");
    } else if (cmd == "isready") std::printf("readyok\n");
    else if (cmd == "ucinewgame") engine.newGame();
    else if (cmd == "position") { engine.wait(); setPosition(pos, in); }
    else if (cmd == "go") { engine.wait(); go(engine, pos, in); }
    else if (cmd == "stop") engine.stop();
    else if (cmd == "ponderhit") engine.ponderhit();
    else if (cmd == "setoption") setOption(engine, in);
    else if (cmd == "d") std::printf("%s\n", pos.fen().c_str());
    else if (cmd == "eval") std::printf("%d\n", evaluate(pos));
    else if (cmd == "bench") bench(engine, 13);
    else if (cmd == "quit") return false;
    else if (!cmd.empty()) std::printf("info string unknown command %s\n", cmd.c_str());
    std::fflush(stdout);
    return true;
}

}  // namespace

#ifdef __EMSCRIPTEN__
// Browser build: the page's worker feeds commands one at a time.
extern "C" void command(const char* line) {
    static Engine* engine = nullptr;
    static Position* pos = nullptr;
    if (!engine) {
        initBitboards();
        initZobrist();
        engine = new Engine;
        pos = new Position;
    }
    execute(*engine, *pos, line);
}
#else
int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    Engine engine;
    if (argc > 1 && std::string(argv[1]) == "bench") {
        bench(engine, argc > 2 ? toInt(argv[2], 13) : 13);
        return 0;
    }
    const std::string self = argc > 0 ? argv[0] : "";
    if (const auto slash = self.find_last_of("/\\"); slash != std::string::npos) programFolder = self.substr(0, slash + 1);
    loadBook();
    Position pos;
    std::string line;
    while (std::getline(std::cin, line) && execute(engine, pos, line)) {}
    engine.stop();
    engine.wait();
}
#endif
