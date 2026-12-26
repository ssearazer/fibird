#pragma once
#include <algorithm>
#include "position.h"

// One training position, shared by the trainer and the self-play generator.
struct Sample {
    U64 occupied;
    std::uint8_t pieces[16];  // one nibble per piece, in the order of the occupied squares
    std::int16_t score;       // centipawns for the side to move
    std::uint8_t side, count;
    std::int8_t result;       // for the side to move: 0 loss, 1 draw, 2 win, -1 unknown
    std::uint8_t pad[3];
};
static_assert(sizeof(Sample) == 32);

inline Sample pack(const Position& pos, int whiteScore) {
    Sample s{};
    s.occupied = pos.occupied();
    for (U64 b = s.occupied; b;) {
        const Piece p = pos.at(popLsb(b));
        s.pieces[s.count / 2] |= std::uint8_t(p << (s.count % 2 * 4));
        s.count++;
    }
    s.side = std::uint8_t(pos.side());
    s.score = std::int16_t(std::clamp(pos.side() == WHITE ? whiteScore : -whiteScore, -3000, 3000));
    s.result = -1;
    return s;
}
