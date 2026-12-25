#pragma once
#include "types.h"

constexpr U64 FILE_A = 0x0101010101010101ULL;
constexpr U64 FILE_H = FILE_A << 7;
constexpr U64 RANK_1 = 0xFFULL;
constexpr U64 fileBB(int f) { return FILE_A << f; }
constexpr U64 rankBB(int r) { return RANK_1 << (8 * r); }

struct Magic {
    U64 mask, magic;
    U64* attacks;
    unsigned shift;
    U64 operator()(U64 occ) const { return attacks[((occ & mask) * magic) >> shift]; }
};

extern Magic rookMagic[64], bishopMagic[64];
extern U64 pawnAtt[2][64], knightAtt[64], kingAtt[64];
extern U64 betweenBB[64][64];  // squares strictly between two aligned squares
extern U64 lineBB[64][64];     // the whole line through two aligned squares

void initBitboards();

inline U64 rookAttacks(int s, U64 occ) { return rookMagic[s](occ); }
inline U64 bishopAttacks(int s, U64 occ) { return bishopMagic[s](occ); }
inline U64 attacksOf(int pt, int s, U64 occ) {
    switch (pt) {
        case KNIGHT: return knightAtt[s];
        case BISHOP: return bishopAttacks(s, occ);
        case ROOK: return rookAttacks(s, occ);
        case QUEEN: return bishopAttacks(s, occ) | rookAttacks(s, occ);
        case KING: return kingAtt[s];
        default: return 0;
    }
}

constexpr U64 north(U64 b) { return b << 8; }
constexpr U64 south(U64 b) { return b >> 8; }
constexpr U64 east(U64 b) { return (b & ~FILE_H) << 1; }
constexpr U64 west(U64 b) { return (b & ~FILE_A) >> 1; }
constexpr U64 forward(Color c, U64 b) { return c == WHITE ? north(b) : south(b); }
constexpr U64 pawnAttacksBB(Color c, U64 b) { return forward(c, east(b) | west(b)); }
constexpr U64 northFill(U64 b) { b |= b << 8; b |= b << 16; return b | b << 32; }
constexpr U64 southFill(U64 b) { b |= b >> 8; b |= b >> 16; return b | b >> 32; }
constexpr U64 forwardFill(Color c, U64 b) { return c == WHITE ? northFill(b) : southFill(b); }

inline int distance(int a, int b) {
    int f = fileOf(a) - fileOf(b), r = rankOf(a) - rankOf(b);
    f = f < 0 ? -f : f;
    r = r < 0 ? -r : r;
    return f > r ? f : r;
}
