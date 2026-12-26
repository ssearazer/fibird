#pragma once
#include <random>
#include <string>
#include <vector>
#include "position.h"

// Opening book in the Polyglot format (16-byte big-endian records sorted by key).
class Book {
public:
    struct Entry {
        U64 key;
        std::uint16_t move, weight;
    };

    bool load(const std::string& path);
    void clear() { entries.clear(); }
    std::size_t size() const { return entries.size(); }

    // A legal book move picked at random in proportion to its weight, or no move.
    // `best` picks the heaviest move instead.
    Move probe(const Position& pos, bool best);

    static U64 key(const Position& pos);
    static std::uint16_t encode(Move m);  // castling is written as "king takes own rook"

private:
    std::vector<Entry> entries;
    std::mt19937_64 rng{std::random_device{}()};
};
