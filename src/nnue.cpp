#include "nnue.h"
#include <algorithm>
#include <bit>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#endif

// The network file is linked into the executable.
#ifdef __EMSCRIPTEN__
alignas(64) static const unsigned char networkBytes[] = {
#include NETWORK_ARRAY
};
static const nnue::Weights& crowplyNetwork = *reinterpret_cast<const nnue::Weights*>(networkBytes);
#else
#ifdef __APPLE__
#define NET_SECTION ".const_data\n"
#define NET_SYMBOL "_crowplyNetwork"
#else
#ifdef _WIN32
#define NET_SECTION ".section .rdata,\"dr\"\n"
#else
#define NET_SECTION ".section .rodata\n"
#endif
#define NET_SYMBOL "crowplyNetwork"
#endif
asm(NET_SECTION ".balign 64\n.globl " NET_SYMBOL "\n" NET_SYMBOL ":\n.incbin \"" NETWORK_PATH "\"\n.byte 0\n.text\n");
extern "C" const nnue::Weights crowplyNetwork;
#endif

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <cstdlib>
#include <sys/mman.h>
// A copy in huge pages: the feature table is read at random and would otherwise miss the TLB.
static const nnue::Weights& network = []() -> const nnue::Weights& {
    constexpr std::size_t PAGE = 2 << 20, bytes = (sizeof(nnue::Weights) + PAGE - 1) / PAGE * PAGE;
    void* p = std::aligned_alloc(PAGE, bytes);
    if (!p) return crowplyNetwork;
    madvise(p, bytes, MADV_HUGEPAGE);
    std::memcpy(p, &crowplyNetwork, sizeof(nnue::Weights));
    return *static_cast<const nnue::Weights*>(p);
}();
#else
static const nnue::Weights& network = crowplyNetwork;
#endif

namespace nnue {

void Evaluator::refresh(const Position& pos, Color view, int kv) {
    Cached& c = cache[view][kv];
    if (!c.used) {
        std::memcpy(c.v, network.featureBias, sizeof c.v);
        std::memset(c.pieces, 0, sizeof c.pieces);
        c.used = true;
    }
    for (Color color : {WHITE, BLACK})
        for (int pt = PAWN; pt <= KING; pt++) {
            const U64 now = pos.pieces(color, pt), before = c.pieces[color][pt];
            for (U64 b = now & ~before; b;) {
                const std::int16_t* f = network.feature[featureIndex(view, kv, makePiece(color, pt), popLsb(b))];
                for (int i = 0; i < HIDDEN; i++) c.v[i] = std::int16_t(c.v[i] + f[i]);
            }
            for (U64 b = before & ~now; b;) {
                const std::int16_t* f = network.feature[featureIndex(view, kv, makePiece(color, pt), popLsb(b))];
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
            if (d.from != NO_SQ) sub[subs++] = network.feature[featureIndex(view, kv, d.piece, d.from)];
            if (d.to != NO_SQ) add[adds++] = network.feature[featureIndex(view, kv, d.piece, d.to)];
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

namespace {

// The product of the two clipped halves of an accumulator, as bytes 0-127.
void activate(const std::int16_t* v, std::uint8_t* out) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi16(QA);
    auto product = [&](int i) {
        const __m256i* p = reinterpret_cast<const __m256i*>(v + i);
        const __m256i* q = reinterpret_cast<const __m256i*>(v + i + HIDDEN / 2);
        const __m256i a = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(p), zero), one);
        const __m256i b = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(q), zero), one);
        return _mm256_mulhi_epu16(_mm256_slli_epi16(a, 7), b);
    };
    for (int i = 0; i < HIDDEN / 2; i += 32) {
        const __m256i packed = _mm256_packus_epi16(product(i), product(i + 16));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + i), _mm256_permute4x64_epi64(packed, 0xD8));
    }
#else
    alignas(64) std::uint16_t t[HIDDEN / 2];
    for (int i = 0; i < HIDDEN / 2; i++) {
        const int a = std::min<int>(std::max<int>(v[i], 0), QA), b = std::min<int>(std::max<int>(v[i + HIDDEN / 2], 0), QA);
        t[i] = std::uint16_t(std::uint32_t(a * b) >> 9);
    }
    for (int i = 0; i < HIDDEN / 2; i++) out[i] = std::uint8_t(t[i]);
#endif
}

// First dense layer: z += x * w. Many inputs are zero, so groups of four zeros are skipped.
void dense(const std::uint8_t* x, const std::int8_t (*w)[L2][4], std::int32_t* z) {
    std::uint16_t active[L1 / 4 + 1];
    int n = 0;
#if defined(__AVX2__)
    for (int i = 0; i < L1 / 4; i += 8) {
        const __m256i g = _mm256_load_si256(reinterpret_cast<const __m256i*>(x + 4 * i));
        unsigned mask = 255u & ~unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(g, _mm256_setzero_si256()))));
        for (; mask; mask &= mask - 1) active[n++] = std::uint16_t(i + std::countr_zero(mask));
    }
#else
    for (int i = 0; i < L1 / 4; i++) {
        std::uint32_t g;
        std::memcpy(&g, x + 4 * i, 4);
        active[n] = std::uint16_t(i);
        n += g != 0;
    }
#endif
    auto group = [x](int i) {
        std::int32_t g;
        std::memcpy(&g, x + 4 * i, 4);
        return g;
    };
#if defined(__AVX2__)
    // Two groups share one widening step. This cannot overflow because the network file keeps
    // |w[0]| + |w[1]| and |w[2]| + |w[3]| of every group within 129 (see save() in train.cpp).
    __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(z)), hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(z + 8));
    const __m256i ones = _mm256_set1_epi16(1);
    if (n & 1) active[n++] = active[0], active[0] = std::uint16_t(L1 / 4);
    for (int k = 0; k < n; k += 2) {
        const __m256i g = _mm256_set1_epi32(active[k] == L1 / 4 ? 0 : group(active[k])), h = _mm256_set1_epi32(group(active[k + 1]));
        const __m256i* p = reinterpret_cast<const __m256i*>(w[active[k] == L1 / 4 ? 0 : active[k]]);
        const __m256i* q = reinterpret_cast<const __m256i*>(w[active[k + 1]]);
        const __m256i a = _mm256_add_epi16(_mm256_maddubs_epi16(g, _mm256_load_si256(p)), _mm256_maddubs_epi16(h, _mm256_load_si256(q)));
        const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(g, _mm256_load_si256(p + 1)), _mm256_maddubs_epi16(h, _mm256_load_si256(q + 1)));
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(a, ones));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(b, ones));
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(z), lo);
    _mm256_store_si256(reinterpret_cast<__m256i*>(z + 8), hi);
#elif defined(__SSSE3__)
    __m128i sum[4];
    for (int i = 0; i < 4; i++) sum[i] = _mm_load_si128(reinterpret_cast<const __m128i*>(z + 4 * i));
    const __m128i ones = _mm_set1_epi16(1);
    for (int k = 0; k < n; k++) {
        const __m128i g = _mm_set1_epi32(group(active[k]));
        const __m128i* p = reinterpret_cast<const __m128i*>(w[active[k]]);
        for (int i = 0; i < 4; i++)
            sum[i] = _mm_add_epi32(sum[i], _mm_madd_epi16(_mm_maddubs_epi16(g, _mm_load_si128(p + i)), ones));
    }
    for (int i = 0; i < 4; i++) _mm_store_si128(reinterpret_cast<__m128i*>(z + 4 * i), sum[i]);
#else
    for (int k = 0; k < n; k++) {
        const std::uint8_t* g = x + 4 * active[k];
        for (int i = 0; i < L2; i++)
            for (int j = 0; j < 4; j++) z[i] += g[j] * w[active[k]][i][j];
    }
#endif
}

}  // namespace

int Evaluator::evaluate(const Position& pos) {
    for (Color c : {WHITE, BLACK})
        if (!stack[top].ready[c]) update(pos, c);

    const Weights& net = network;
    const int b = outputBucket(popcount(pos.occupied()));
    alignas(64) std::uint8_t x[L1];
    activate(stack[top].v[pos.side()], x);
    activate(stack[top].v[~pos.side()], x + HIDDEN / 2);

    alignas(64) std::int32_t z[L2];
    std::memcpy(z, net.b1[b], sizeof z);
    dense(x, net.w1[b], z);

    alignas(64) float h[2 * L2], y[L3];
    for (int i = 0; i < L2; i++) {
        const float f = float(z[i]) * (1.0f / (QX * QW));
        h[i] = std::min(std::max(f, 0.0f), 1.0f);
        h[L2 + i] = std::min(f * f, 1.0f);
    }
    std::memcpy(y, net.b2[b], sizeof y);
    for (int i = 0; i < 2 * L2; i++)
        for (int j = 0; j < L3; j++) y[j] += h[i] * net.w2[b][i][j];
    float value = net.b3[b];
    for (int j = 0; j < L3; j++) value += std::min(std::max(y[j], 0.0f), 1.0f) * net.w3[b][j];
    return int(std::clamp(value * net.scale, -10000.0f, 10000.0f));
}

}  // namespace nnue

int evaluate(const Position& pos) {
    static thread_local nnue::Evaluator evaluator;
    evaluator.reset();
    return evaluator.evaluate(pos);
}
