#include "nnue.h"
#include <algorithm>
#include <cstring>

// The network file is linked into the executable.
#ifdef __EMSCRIPTEN__
alignas(64) static const unsigned char networkBytes[] = {
#include NETWORK_ARRAY
};
static const nnue::Weights& fibirdNetwork = *reinterpret_cast<const nnue::Weights*>(networkBytes);
#else
#ifdef __APPLE__
#define NET_SECTION ".const_data\n"
#define NET_SYMBOL "_fibirdNetwork"
#else
#ifdef _WIN32
#define NET_SECTION ".section .rdata,\"dr\"\n"
#else
#define NET_SECTION ".section .rodata\n"
#endif
#define NET_SYMBOL "fibirdNetwork"
#endif
asm(NET_SECTION ".balign 64\n.globl " NET_SYMBOL "\n" NET_SYMBOL ":\n.incbin \"" NETWORK_PATH "\"\n.byte 0\n.text\n");
extern "C" const nnue::Weights fibirdNetwork;
#endif

namespace nnue {

void Evaluator::refresh(const Position& pos, Color view, int kv) {
    Cached& c = cache[view][kv];
    if (!c.used) {
        std::memcpy(c.v, fibirdNetwork.featureBias, sizeof c.v);
        std::memset(c.pieces, 0, sizeof c.pieces);
        c.used = true;
    }
    for (Color color : {WHITE, BLACK})
        for (int pt = PAWN; pt <= KING; pt++) {
            const U64 now = pos.pieces(color, pt), before = c.pieces[color][pt];
            for (U64 b = now & ~before; b;) {
                const std::int16_t* f = fibirdNetwork.feature[featureIndex(view, kv, makePiece(color, pt), popLsb(b))];
                for (int i = 0; i < HIDDEN; i++) c.v[i] = std::int16_t(c.v[i] + f[i]);
            }
            for (U64 b = before & ~now; b;) {
                const std::int16_t* f = fibirdNetwork.feature[featureIndex(view, kv, makePiece(color, pt), popLsb(b))];
                for (int i = 0; i < HIDDEN; i++) c.v[i] = std::int16_t(c.v[i] - f[i]);
            }
            c.pieces[color][pt] = now;
        }
    std::memcpy(stack[top].v[view], c.v, sizeof c.v);
    stack[top].ready[view] = true;
}

void Evaluator::update(const Position& pos, Color view) {
    const int kv = kingView(view, pos.king(view));

    // Walk back to the last accumulator that is still valid for this side.
    int from = top;
    while (from > 0 && !stack[from].ready[view]) {
        const Change& king = pos.stateBack(top - from).changes[0];
        if (king.piece == makePiece(view, KING) && kingView(view, king.from) != kingView(view, king.to)) break;
        from--;
    }
    if (!stack[from].ready[view]) return refresh(pos, view, kv);

    for (int k = from + 1; k <= top; k++) {
        const State& s = pos.stateBack(top - k);
        const std::int16_t *in = stack[k - 1].v[view], *add[2], *sub[2];
        std::int16_t* out = stack[k].v[view];
        int adds = 0, subs = 0;
        for (int c = 0; c < s.changeCount; c++) {
            const Change& d = s.changes[c];
            if (d.from != NO_SQ) sub[subs++] = fibirdNetwork.feature[featureIndex(view, kv, d.piece, d.from)];
            if (d.to != NO_SQ) add[adds++] = fibirdNetwork.feature[featureIndex(view, kv, d.piece, d.to)];
        }
        if (adds == 1 && subs == 1)
            for (int i = 0; i < HIDDEN; i++) out[i] = std::int16_t(in[i] + add[0][i] - sub[0][i]);
        else if (adds == 1 && subs == 2)
            for (int i = 0; i < HIDDEN; i++) out[i] = std::int16_t(in[i] + add[0][i] - sub[0][i] - sub[1][i]);
        else if (adds == 2)
            for (int i = 0; i < HIDDEN; i++) out[i] = std::int16_t(in[i] + add[0][i] + add[1][i] - sub[0][i] - sub[1][i]);
        else
            std::memcpy(out, in, sizeof stack[k].v[view]);
        stack[k].ready[view] = true;
    }
}

int Evaluator::evaluate(const Position& pos) {
    for (Color c : {WHITE, BLACK})
        if (!stack[top].ready[c]) update(pos, c);

    const int bucket = outputBucket(popcount(pos.occupied()));
    const std::int16_t* weights = fibirdNetwork.output[bucket];
    std::int32_t sum = 0;
    for (Color c : {pos.side(), ~pos.side()}) {
        const std::int16_t* v = stack[top].v[c];
        // |weight| <= 127 and x <= 255, so x * weight fits in 16 bits. Two loops vectorise far better than one.
        alignas(64) std::int16_t x[HIDDEN], y[HIDDEN];
        for (int i = 0; i < HIDDEN; i++) {
            x[i] = std::min<std::int16_t>(std::max<std::int16_t>(v[i], 0), QA);
            y[i] = std::int16_t(x[i] * weights[i]);
        }
        for (int i = 0; i < HIDDEN; i++) sum += std::int32_t(x[i]) * std::int32_t(y[i]);
        weights += HIDDEN;
    }
    const std::int64_t y = sum / QA + fibirdNetwork.outputBias[bucket];
    return int(std::clamp<std::int64_t>(y * SCALE / (QA * QB), -10000, 10000));
}

}  // namespace nnue

int evaluate(const Position& pos) {
    static thread_local nnue::Evaluator evaluator;
    evaluator.reset();
    return evaluator.evaluate(pos);
}
