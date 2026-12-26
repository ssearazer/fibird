#pragma once
#include "position.h"

// Evaluation network.
//   768 piece-square inputs seen from each side, with separate weights for four king zones
//   -> 768 per side, clipped to [0, 1], halves multiplied pairwise -> 2 x 384
//   -> 16, clipped and squared-clipped -> 32 -> 1; these layers depend on the number of pieces.
// The board is mirrored so that the king of the viewing side is always on files a-d.
namespace nnue {

constexpr int KING_ZONES = 4, INPUTS = 768 * KING_ZONES, HIDDEN = 768, BUCKETS = 8;
constexpr int L1 = HIDDEN, L2 = 16, L3 = 32;  // L1: both sides after the pairwise product
constexpr int QA = 255;      // feature weights and accumulators
constexpr int QX = 127;      // the product of two clipped halves, (QA * QA) >> 9
constexpr int QW = 64;       // weights of the first dense layer

struct Weights {
    alignas(64) std::int16_t feature[INPUTS][HIDDEN];
    alignas(64) std::int16_t featureBias[HIDDEN];
    alignas(64) std::int8_t w1[BUCKETS][L1 / 4][L2][4];  // grouped by four inputs for byte dot products
    alignas(64) std::int32_t b1[BUCKETS][L2];
    alignas(64) float w2[BUCKETS][2 * L2][L3];
    alignas(64) float b2[BUCKETS][L3];
    alignas(64) float w3[BUCKETS][L3];
    alignas(64) float b3[BUCKETS];
    alignas(64) float scale;     // network output to centipawns
};

constexpr bool mirrored(int kingSquare) { return fileOf(kingSquare) >= 4; }
// King zone 0-3 with the mirror flag in bit 2: weights stay the same while this value does.
constexpr int kingView(Color view, int king) {
    const int s = relSquare(view, king), file = fileOf(s) < 4 ? fileOf(s) : 7 - fileOf(s);
    const int zone = rankOf(s) == 0 ? file >= 2 : rankOf(s) == 1 ? 2 : 3;
    return zone | mirrored(king) << 2;
}
constexpr int featureIndex(Color view, int kingView, Piece p, int s) {
    return (kingView & 3) * 768 + (colorOf(p) != view) * 384 + typeOf(p) * 64 + (relSquare(view, s) ^ (kingView & 4 ? 7 : 0));
}
constexpr int outputBucket(int pieces) { return (pieces - 2) / 4; }

struct Accumulator {
    alignas(64) std::int16_t v[2][HIDDEN];
    bool ready[2];
};

// Stack of accumulators that follows make/unmake and is brought up to date lazily.
class Evaluator {
public:
    void reset() { top = 0; stack[0].ready[0] = stack[0].ready[1] = false; }
    void push() { ++top; stack[top].ready[0] = stack[top].ready[1] = false; }
    void pop() { --top; }
    int evaluate(const Position& pos);

private:
    void update(const Position& pos, Color view);
    void refresh(const Position& pos, Color view, int kv);

    // Last accumulator built for each king view, so that a refresh only applies the difference.
    struct Cached {
        alignas(64) std::int16_t v[HIDDEN];
        U64 pieces[2][6];
        bool used = false;
    };
    Cached cache[2][8];
    Accumulator stack[MAX_PLY + 8];
    int top = 0;
};

}  // namespace nnue

// Static evaluation in centipawns for the side to move, computed from scratch.
int evaluate(const Position& pos);
