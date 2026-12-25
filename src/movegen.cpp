#include "movegen.h"

template <GenType G>
void generateMoves(const Position& pos, MoveList& out) {
    constexpr bool ALL = G == ALL_MOVES;
    const Color us = pos.side(), them = ~us;
    const U64 own = pos.pieces(us), enemy = pos.pieces(them), occ = own | enemy;
    const int ksq = pos.king(us);
    const U64 checkers = pos.checkers();

    for (U64 b = kingAtt[ksq] & (ALL ? ~own : enemy); b;) {
        int to = popLsb(b);
        if (!pos.attacked(to, them, occ ^ bit(ksq))) out.add(Move(ksq, to, enemy & bit(to) ? CAPTURE : QUIET));
    }
    if (several(checkers)) return;

    const U64 checkMask = checkers ? betweenBB[ksq][lsb(checkers)] | checkers : ~0ULL;
    const U64 orth = pos.pieces(them, ROOK) | pos.pieces(them, QUEEN);
    const U64 diag = pos.pieces(them, BISHOP) | pos.pieces(them, QUEEN);

    U64 pinned = 0;
    for (U64 b = (rookAttacks(ksq, enemy) & orth) | (bishopAttacks(ksq, enemy) & diag); b;) {
        U64 blockers = betweenBB[ksq][popLsb(b)] & own;
        if (blockers && !several(blockers)) pinned |= blockers;
    }

    const U64 targets = checkMask & (ALL ? ~own : enemy);
    for (int pt = KNIGHT; pt <= QUEEN; pt++)
        for (U64 b = pos.pieces(us, pt); b;) {
            int from = popLsb(b);
            U64 att = attacksOf(pt, from, occ) & targets;
            if (pinned & bit(from)) att &= lineBB[ksq][from];
            while (att) {
                int to = popLsb(att);
                out.add(Move(from, to, enemy & bit(to) ? CAPTURE : QUIET));
            }
        }

    // Pawns.
    const U64 pawns = pos.pieces(us, PAWN), empty = ~occ;
    const int up = us == WHITE ? 8 : -8;
    const U64 lastRank = us == WHITE ? rankBB(7) : rankBB(0);
    const U64 third = us == WHITE ? rankBB(2) : rankBB(5);
    auto legal = [&](int from, int to) { return !(pinned & bit(from)) || (lineBB[ksq][from] & bit(to)); };
    auto promote = [&](int from, int to, int base) {
        out.add(Move(from, to, base + QUEEN - KNIGHT));
        if (ALL)
            for (int pt : {KNIGHT, ROOK, BISHOP}) out.add(Move(from, to, base + pt - KNIGHT));
    };

    const U64 push1 = forward(us, pawns) & empty;
    for (U64 b = push1 & lastRank & checkMask; b;) {
        int to = popLsb(b);
        if (legal(to - up, to)) promote(to - up, to, PROMO);
    }
    if (ALL) {
        for (U64 b = push1 & ~lastRank & checkMask; b;) {
            int to = popLsb(b);
            if (legal(to - up, to)) out.add(Move(to - up, to, QUIET));
        }
        for (U64 b = forward(us, push1 & third) & empty & checkMask; b;) {
            int to = popLsb(b);
            if (legal(to - 2 * up, to)) out.add(Move(to - 2 * up, to, DOUBLE_PUSH));
        }
    }
    for (int d : {1, -1}) {
        for (U64 b = forward(us, d == 1 ? east(pawns) : west(pawns)) & enemy & checkMask; b;) {
            int to = popLsb(b), from = to - up - d;
            if (!legal(from, to)) continue;
            if (lastRank & bit(to)) promote(from, to, PROMO_CAPTURE);
            else out.add(Move(from, to, CAPTURE));
        }
    }

    const int ep = pos.state().ep;
    if (ep != NO_SQ && (checkMask & (bit(ep) | bit(ep ^ 8)))) {
        for (U64 b = pawnAtt[them][ep] & pawns; b;) {
            int from = popLsb(b);
            // Two pawns leave the board lines at once, so test the sliders directly.
            U64 after = (occ ^ bit(from) ^ bit(ep ^ 8)) | bit(ep);
            if (!(rookAttacks(ksq, after) & orth) && !(bishopAttacks(ksq, after) & diag))
                out.add(Move(from, ep, EN_PASSANT));
        }
    }

    if (ALL && !checkers) {
        const int rights = pos.state().castling >> (us * 2);
        if ((rights & WK) && !(occ & (bit(ksq + 1) | bit(ksq + 2))) && !pos.attacked(ksq + 1, them, occ) &&
            !pos.attacked(ksq + 2, them, occ))
            out.add(Move(ksq, ksq + 2, CASTLE_K));
        if ((rights & WQ) && !(occ & (bit(ksq - 1) | bit(ksq - 2) | bit(ksq - 3))) &&
            !pos.attacked(ksq - 1, them, occ) && !pos.attacked(ksq - 2, them, occ))
            out.add(Move(ksq, ksq - 2, CASTLE_Q));
    }
}

template void generateMoves<ALL_MOVES>(const Position&, MoveList&);
template void generateMoves<NOISY_MOVES>(const Position&, MoveList&);

U64 perft(Position& pos, int depth) {
    MoveList ml;
    generateMoves<ALL_MOVES>(pos, ml);
    if (depth <= 1) return depth == 1 ? ml.size : 1;
    U64 n = 0;
    for (Move m : ml) {
        pos.make(m);
        n += perft(pos, depth - 1);
        pos.unmake(m);
    }
    return n;
}
