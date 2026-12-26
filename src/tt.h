#pragma once
#include <atomic>
#include <cstddef>
#include <memory>
#include "types.h"

enum Bound : int { BOUND_NONE, BOUND_UPPER, BOUND_LOWER, BOUND_EXACT };

struct TTData {
    Move move;
    int score = 0, eval = NO_EVAL, depth = -1;
    Bound bound = BOUND_NONE;
    bool pv = false;  // was once part of a principal variation
};

// Shared lock-free table. The stored key is XORed with the data, so an entry
// torn by two threads writing at once simply fails to match.
class TranspositionTable {
public:
    bool resize(std::size_t megabytes);
    void clear();
    void newSearch() { generation = (generation + 1) & 31; }
    bool probe(U64 key, int ply, TTData& out) const;
    void store(U64 key, int ply, Move move, int score, int eval, int depth, Bound bound, bool pv);
    void prefetch(U64 key) const { __builtin_prefetch(&buckets[index(key)]); }
    int hashfull() const;

private:
    struct Entry { std::atomic<U64> key, data; };
    struct alignas(64) Bucket { Entry e[4]; };
    std::size_t index(U64 key) const { return std::size_t((unsigned __int128)key * count >> 64); }

    struct Free { void operator()(Bucket* b) const; };
    std::unique_ptr<Bucket[], Free> buckets;
    std::size_t count = 0;
    unsigned generation = 0;
};
