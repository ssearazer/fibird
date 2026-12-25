#include "bitboard.h"

Magic rookMagic[64], bishopMagic[64];
U64 pawnAtt[2][64], knightAtt[64], kingAtt[64];
U64 betweenBB[64][64], lineBB[64][64];

namespace {

U64 rookTable[0x19000], bishopTable[0x1480];
constexpr int ROOK_DIRS[4][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
constexpr int BISHOP_DIRS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

U64 slide(int sq, U64 occ, const int dirs[4][2]) {
    U64 att = 0;
    for (int d = 0; d < 4; d++)
        for (int f = fileOf(sq) + dirs[d][0], r = rankOf(sq) + dirs[d][1];
             f >= 0 && f < 8 && r >= 0 && r < 8; f += dirs[d][0], r += dirs[d][1]) {
            att |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
        }
    return att;
}

// Precomputed so that the engine starts instantly: 64 rook magics, then 64 bishop magics.
constexpr U64 MAGICS[2][64] = {
#include "magics.inc"
};

void initMagics(Magic* magics, U64* table, const int dirs[4][2], const U64* constants) {
    for (int sq = 0; sq < 64; sq++) {
        Magic& m = magics[sq];
        U64 edges = ((rankBB(0) | rankBB(7)) & ~rankBB(rankOf(sq))) | ((FILE_A | FILE_H) & ~fileBB(fileOf(sq)));
        m.mask = slide(sq, 0, dirs) & ~edges;
        m.magic = constants[sq];
        m.shift = 64 - popcount(m.mask);
        m.attacks = table;
        U64 sub = 0;
        do {
            m.attacks[(sub * m.magic) >> m.shift] = slide(sq, sub, dirs);
            sub = (sub - m.mask) & m.mask;
        } while (sub);
        table += bit(popcount(m.mask));
    }
}

}  // namespace

void initBitboards() {
    initMagics(rookMagic, rookTable, ROOK_DIRS, MAGICS[0]);
    initMagics(bishopMagic, bishopTable, BISHOP_DIRS, MAGICS[1]);

    for (int s = 0; s < 64; s++) {
        U64 b = bit(s);
        pawnAtt[WHITE][s] = pawnAttacksBB(WHITE, b);
        pawnAtt[BLACK][s] = pawnAttacksBB(BLACK, b);
        U64 row = b | east(b) | west(b);
        kingAtt[s] = (row | north(row) | south(row)) & ~b;
        U64 e1 = east(b), w1 = west(b), e2 = east(e1), w2 = west(w1);
        knightAtt[s] = (e1 | w1) << 16 | (e1 | w1) >> 16 | (e2 | w2) << 8 | (e2 | w2) >> 8;
    }
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++) {
            if (a == b) continue;
            for (int pt : {BISHOP, ROOK})
                if (attacksOf(pt, a, 0) & bit(b)) {
                    lineBB[a][b] = (attacksOf(pt, a, 0) & attacksOf(pt, b, 0)) | bit(a) | bit(b);
                    betweenBB[a][b] = attacksOf(pt, a, bit(b)) & attacksOf(pt, b, bit(a));
                }
        }
}
