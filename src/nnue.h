#pragma once
#include "position.h"

// Evaluation network: 768 piece-square inputs seen from each side, one shared hidden
// layer, squared clipped ReLU and an output that depends on the number of pieces.
// The board is mirrored so that the king of the viewing side is always on files a-d.
namespace nnue {

constexpr int INPUTS = 768, HIDDEN = 256, BUCKETS = 8;
constexpr int QA = 255, QB = 64, SCALE = 400;

struct Weights {
    alignas(64) std::int16_t feature[INPUTS][HIDDEN];
    alignas(64) std::int16_t featureBias[HIDDEN];
    alignas(64) std::int16_t output[BUCKETS][2 * HIDDEN];
    alignas(64) std::int32_t outputBias[BUCKETS];
};

constexpr bool mirrored(int kingSquare) { return fileOf(kingSquare) >= 4; }
constexpr int featureIndex(Color view, bool mirror, Piece p, int s) {
    return (colorOf(p) != view) * 384 + typeOf(p) * 64 + (relSquare(view, s) ^ (mirror ? 7 : 0));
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
    Accumulator stack[MAX_PLY + 8];
    int top = 0;
};

}  // namespace nnue

// Static evaluation in centipawns for the side to move, computed from scratch.
int evaluate(const Position& pos);
