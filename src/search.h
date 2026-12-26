#pragma once
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>
#include "params.h"
#include "position.h"
#include "tt.h"

struct Limits {
    std::int64_t time[2] = {-1, -1}, inc[2] = {0, 0}, movetime = -1;
    int movestogo = 0, depth = MAX_PLY - 1;
    U64 nodes = 0;             // 0 = unlimited
    bool infinite = false;     // hold bestmove until "stop"
    bool ponder = false;       // hold it until "ponderhit" or "stop"
    std::vector<Move> searchMoves;
};

struct SearchResult {
    Move best, ponder;
    int score = 0, depth = 0;
    U64 nodes = 0;
};

class Worker;

class Engine {
public:
    Engine();
    ~Engine();

    void start(const Position& pos, const Limits& limits);  // asynchronous, prints bestmove
    void stop() { pondering = false; stopFlag = true; }
    void ponderhit() { pondering = false; }
    void wait();
    SearchResult searchSync(const Position& pos, const Limits& limits, bool quiet);
    void newGame();
    void setThreads(int n);
    bool setHash(int megabytes) { return tt.resize(std::size_t(megabytes)); }

    SearchParams params;
    int multiPv = 1;
    int moveOverhead = 30;

private:
    friend class Worker;
    SearchResult run(const Position& pos, const Limits& limits, bool quiet);
    void setTimeLimits(const Limits& limits, Color us);
    std::int64_t elapsed() const;
    U64 totalNodes() const;

    TranspositionTable tt;
    std::vector<std::unique_ptr<Worker>> workers;
    std::thread thread;
    std::atomic<bool> stopFlag{false}, pondering{false};
    std::chrono::steady_clock::time_point startTime;
    std::int64_t softLimit = -1, hardLimit = -1;  // milliseconds, -1 = none
    U64 nodeLimit = 0;
};
