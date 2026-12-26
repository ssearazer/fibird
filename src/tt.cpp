#include "tt.h"
#include <algorithm>
#include <cstdlib>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#endif
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
// data: move 16 | score 16 | eval 16 | depth 8 | bound 2 | pv 1 | generation 5
constexpr auto RLX = std::memory_order_relaxed;
int depthOf(U64 d) { return int(d >> 48 & 255); }
Bound boundOf(U64 d) { return Bound(d >> 56 & 3); }
unsigned genOf(U64 d) { return unsigned(d >> 59); }
}  // namespace

void TranspositionTable::Free::operator()(Bucket* b) const {
#ifdef _WIN32
    _aligned_free(b);
#else
    std::free(b);
#endif
}

bool TranspositionTable::resize(std::size_t mb) {
    const std::size_t n = std::max<std::size_t>(1, mb) * 1024 * 1024 / sizeof(Bucket);
    buckets.reset();
    count = 0;
    for (std::size_t c = n; c; c /= 2) {
        // 2 MB alignment lets Linux back the table with huge pages.
        constexpr std::size_t PAGE = 2 << 20;
        const std::size_t bytes = (c * sizeof(Bucket) + PAGE - 1) / PAGE * PAGE;
#ifdef _WIN32
        void* memory = _aligned_malloc(bytes, 64);
#else
        void* memory = std::aligned_alloc(PAGE, bytes);
#endif
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (memory) madvise(memory, bytes, MADV_HUGEPAGE);
#endif
        buckets.reset(static_cast<Bucket*>(memory));
        if (buckets) {
            count = c;
            break;
        }
    }
    if (!count) throw std::bad_alloc();
    clear();
    return count == n;
}

void TranspositionTable::clear() {
    for (std::size_t i = 0; i < count; i++)
        for (Entry& e : buckets[i].e) {
            e.key.store(0, RLX);
            e.data.store(0, RLX);
        }
    generation = 0;
}

bool TranspositionTable::probe(U64 key, int ply, TTData& out) const {
    for (const Entry& e : buckets[index(key)].e) {
        const U64 d = e.data.load(RLX);
        if ((e.key.load(RLX) ^ d) != key || boundOf(d) == BOUND_NONE) continue;
        out.move = Move(std::uint16_t(d));
        out.score = std::int16_t(d >> 16);
        out.eval = std::int16_t(d >> 32);
        out.depth = depthOf(d);
        out.bound = boundOf(d);
        out.pv = d >> 58 & 1;
        // Mate scores are stored relative to the node, not to the root.
        if (out.score > MATE_BOUND) out.score -= ply;
        else if (out.score < -MATE_BOUND) out.score += ply;
        return true;
    }
    return false;
}

void TranspositionTable::store(U64 key, int ply, Move move, int score, int eval, int depth, Bound bound, bool pv) {
    if (score > MATE_BOUND) score += ply;
    else if (score < -MATE_BOUND) score -= ply;

    Entry* slot = nullptr;
    int worst = 1 << 30;
    for (Entry& e : buckets[index(key)].e) {
        const U64 d = e.data.load(RLX);
        if ((e.key.load(RLX) ^ d) == key && boundOf(d) != BOUND_NONE) {
            if (!move) move = Move(std::uint16_t(d));
            if (bound != BOUND_EXACT && genOf(d) == generation && depth + 3 < depthOf(d)) return;
            slot = &e;
            break;
        }
        const int value = boundOf(d) == BOUND_NONE ? -1000 : depthOf(d) - 4 * int((generation - genOf(d)) & 31);
        if (value < worst) {
            worst = value;
            slot = &e;
        }
    }
    const U64 d = U64(move.v) | U64(std::uint16_t(score)) << 16 | U64(std::uint16_t(eval)) << 32 |
                  U64(std::clamp(depth, 0, 255)) << 48 | U64(bound) << 56 | U64(pv) << 58 | U64(generation) << 59;
    slot->key.store(key ^ d, RLX);
    slot->data.store(d, RLX);
}

int TranspositionTable::hashfull() const {
    int used = 0;
    const std::size_t n = std::min<std::size_t>(250, count);
    for (std::size_t i = 0; i < n; i++)
        for (const Entry& e : buckets[i].e) {
            const U64 d = e.data.load(RLX);
            used += boundOf(d) != BOUND_NONE && genOf(d) == generation;
        }
    return used * 250 / int(n);
}
