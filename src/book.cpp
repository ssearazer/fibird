#include "book.h"
#include <algorithm>
#include <fstream>
#include "movegen.h"

namespace {
constexpr U64 RANDOM[781] = {
#include "polyglot.inc"
};
}  // namespace

U64 Book::key(const Position& pos) {
    U64 k = 0;
    for (U64 b = pos.occupied(); b;) {
        const int s = popLsb(b);
        const Piece p = pos.at(s);
        k ^= RANDOM[64 * (2 * typeOf(p) + (colorOf(p) == WHITE)) + s];
    }
    for (int i = 0; i < 4; i++)
        if (pos.state().castling >> i & 1) k ^= RANDOM[768 + i];
    if (pos.state().ep != NO_SQ) k ^= RANDOM[772 + fileOf(pos.state().ep)];
    if (pos.side() == WHITE) k ^= RANDOM[780];
    return k;
}

std::uint16_t Book::encode(Move m) {
    int to = m.to();
    if (m.flag() == CASTLE_K) to++;
    else if (m.flag() == CASTLE_Q) to -= 2;
    return std::uint16_t(to | m.from() << 6 | (m.isPromo() ? m.promoType() : 0) << 12);
}

bool Book::load(const std::string& path) {
    entries.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    unsigned char r[16];
    auto number = [&r](int at, int bytes) {
        U64 v = 0;
        for (int i = 0; i < bytes; i++) v = v << 8 | r[at + i];
        return v;
    };
    while (in.read(reinterpret_cast<char*>(r), sizeof r))
        entries.push_back({number(0, 8), std::uint16_t(number(8, 2)), std::uint16_t(number(10, 2))});
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.key < b.key; });
    return !entries.empty();
}

Move Book::probe(const Position& pos, bool best) {
    const U64 k = key(pos);
    auto it = std::lower_bound(entries.begin(), entries.end(), k, [](const Entry& e, U64 v) { return e.key < v; });
    MoveList legal;
    generateMoves<ALL_MOVES>(pos, legal);
    Move choice;
    std::uint32_t total = 0, top = 0;
    for (; it != entries.end() && it->key == k; ++it) {
        if (!it->weight) continue;
        for (Move m : legal) {
            if (encode(m) != it->move) continue;
            // Do not walk into a repetition just because the book says so.
            Position next = pos;
            next.make(m);
            if (next.isDraw(0)) break;
            total += it->weight;
            if (best ? it->weight > top : rng() % total < it->weight) choice = m;
            top = std::max<std::uint32_t>(top, it->weight);
            break;
        }
    }
    return choice;
}
