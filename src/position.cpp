#include "position.h"
#include <algorithm>
#include <sstream>
#include "movegen.h"

namespace {

struct Zobrist {
    U64 piece[16][64], ep[8], castling[16], side;
} Z;

constexpr char PIECE_CHARS[] = "PNBRQK??pnbrqk";

int castleMask(int s) {
    switch (s) {
        case 0: return ~WQ;
        case 4: return ~(WK | WQ);
        case 7: return ~WK;
        case 56: return ~BQ;
        case 60: return ~(BK | BQ);
        case 63: return ~BK;
        default: return ~0;
    }
}
int CASTLE_MASK[64];

// Cuckoo hash of the key change of every reversible piece move.
U64 cuckooKey[8192];
Move cuckooMove[8192];
int hash1(U64 k) { return int(k & 0x1FFF); }
int hash2(U64 k) { return int(k >> 16 & 0x1FFF); }

}  // namespace

void initZobrist() {
    U64 x = 0x1234567890ABCDEFULL;
    auto next = [&] {  // splitmix64
        U64 z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    for (auto& p : Z.piece) for (U64& k : p) k = next();
    for (U64& k : Z.ep) k = next();
    for (U64& k : Z.castling) k = next();
    Z.side = next();
    for (int s = 0; s < 64; s++) CASTLE_MASK[s] = castleMask(s);

    for (Color c : {WHITE, BLACK})
        for (int pt = KNIGHT; pt <= KING; pt++)
            for (int a = 0; a < 64; a++)
                for (int b = a + 1; b < 64; b++) {
                    if (!(attacksOf(pt, a, 0) & bit(b))) continue;
                    Move m(a, b, QUIET);
                    const Piece pc = makePiece(c, pt);
                    U64 k = Z.piece[pc][a] ^ Z.piece[pc][b] ^ Z.side;
                    for (int i = hash1(k);;) {
                        std::swap(cuckooKey[i], k);
                        std::swap(cuckooMove[i], m);
                        if (!m) break;
                        i = i == hash1(k) ? hash2(k) : hash1(k);
                    }
                }
}

void Position::put(Piece p, int s) {
    board[s] = p;
    byType[typeOf(p)] |= bit(s);
    byColor[colorOf(p)] |= bit(s);
}

void Position::remove(int s) {
    Piece p = board[s];
    board[s] = EMPTY;
    byType[typeOf(p)] ^= bit(s);
    byColor[colorOf(p)] ^= bit(s);
}

void Position::computeKeys() {
    State& n = st.back();
    n.key = n.pawnKey = n.nonPawnKey[0] = n.nonPawnKey[1] = 0;
    for (U64 b = occupied(); b;) {
        int s = popLsb(b);
        U64 k = Z.piece[board[s]][s];
        n.key ^= k;
        if (typeOf(board[s]) == PAWN) n.pawnKey ^= k;
        else n.nonPawnKey[colorOf(board[s])] ^= k;
    }
    if (stm == BLACK) n.key ^= Z.side;
    if (n.ep != NO_SQ) n.key ^= Z.ep[fileOf(n.ep)];
    n.key ^= Z.castling[n.castling];
}

bool Position::set(const std::string& fenStr) {
    std::istringstream in(fenStr);
    std::string placement, side, castling = "-", ep = "-";
    int half = 0, full = 1;
    if (!(in >> placement >> side)) return false;
    in >> castling >> ep;
    if (!(in >> half)) half = 0;
    if (!(in >> full)) full = 1;

    Position p{*this};
    for (U64& b : p.byType) b = 0;
    for (U64& b : p.byColor) b = 0;
    std::fill(std::begin(p.board), std::end(p.board), EMPTY);
    p.st.assign(1, State{});
    p.st.reserve(512);

    int f = 0, r = 7;
    for (char c : placement) {
        if (c == '/') {
            if (f != 8 || --r < 0) return false;
            f = 0;
        } else if (c >= '1' && c <= '8') {
            f += c - '0';
            if (f > 8) return false;
        } else {
            const char* hit = std::find(PIECE_CHARS, PIECE_CHARS + 14, c);
            if (hit == PIECE_CHARS + 14 || c == '?' || f > 7) return false;
            p.put(Piece(hit - PIECE_CHARS), r * 8 + f++);
        }
    }
    if (r != 0 || f != 8 || (side != "w" && side != "b")) return false;
    p.stm = side == "w" ? WHITE : BLACK;
    for (Color c : {WHITE, BLACK})
        if (popcount(p.pieces(c, KING)) != 1 || popcount(p.pieces(c)) > 16) return false;
    if (p.pieces(PAWN) & (rankBB(0) | rankBB(7))) return false;
    if (p.attacked(p.king(~p.stm), p.stm, p.occupied())) return false;

    State& s = p.st.back();
    auto right = [&](char c, int flag, Color col, int ksq, int rsq) {
        if (castling.find(c) != std::string::npos && p.board[ksq] == makePiece(col, KING) &&
            p.board[rsq] == makePiece(col, ROOK))
            s.castling |= flag;
    };
    right('K', WK, WHITE, 4, 7);
    right('Q', WQ, WHITE, 4, 0);
    right('k', BK, BLACK, 60, 63);
    right('q', BQ, BLACK, 60, 56);

    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && ep[1] == (p.stm == WHITE ? '6' : '3')) {
        int sq = (ep[1] - '1') * 8 + ep[0] - 'a';
        if (p.board[sq ^ 8] == makePiece(~p.stm, PAWN) && p.board[sq] == EMPTY &&
            (pawnAtt[~p.stm][sq] & p.pieces(p.stm, PAWN)))
            s.ep = std::uint8_t(sq);
    }
    s.halfmoves = std::clamp(half, 0, 1000);
    s.checkers = p.attackersTo(p.king(p.stm), p.occupied()) & p.pieces(~p.stm);
    p.fullmove = std::max(full, 1);
    p.computeKeys();
    *this = std::move(p);
    return true;
}

std::string Position::fen() const {
    std::ostringstream out;
    for (int r = 7; r >= 0; r--) {
        int gap = 0;
        for (int f = 0; f < 8; f++) {
            Piece p = board[r * 8 + f];
            if (p == EMPTY) { gap++; continue; }
            if (gap) out << gap;
            gap = 0;
            out << PIECE_CHARS[p];
        }
        if (gap) out << gap;
        if (r) out << '/';
    }
    const State& s = st.back();
    out << (stm == WHITE ? " w " : " b ");
    if (!s.castling) out << '-';
    for (int i = 0; i < 4; i++) if (s.castling >> i & 1) out << "KQkq"[i];
    out << ' ';
    if (s.ep == NO_SQ) out << '-';
    else out << char('a' + fileOf(s.ep)) << char('1' + rankOf(s.ep));
    out << ' ' << s.halfmoves << ' ' << fullmove;
    return out.str();
}

U64 Position::attackersTo(int s, U64 occ) const {
    return (pawnAtt[BLACK][s] & pieces(WHITE, PAWN)) | (pawnAtt[WHITE][s] & pieces(BLACK, PAWN)) |
           (knightAtt[s] & byType[KNIGHT]) | (kingAtt[s] & byType[KING]) |
           (bishopAttacks(s, occ) & (byType[BISHOP] | byType[QUEEN])) |
           (rookAttacks(s, occ) & (byType[ROOK] | byType[QUEEN]));
}

bool Position::attacked(int s, Color by, U64 occ) const {
    U64 them = byColor[by];
    return (pawnAtt[~by][s] & them & byType[PAWN]) || (knightAtt[s] & them & byType[KNIGHT]) ||
           (kingAtt[s] & them & byType[KING]) ||
           (bishopAttacks(s, occ) & them & (byType[BISHOP] | byType[QUEEN])) ||
           (rookAttacks(s, occ) & them & (byType[ROOK] | byType[QUEEN]));
}

void Position::make(Move m) {
    State n = st.back();
    const Color us = stm, them = ~us;
    const int from = m.from(), to = m.to(), flag = m.flag();
    const Piece pc = board[from];

    auto toggle = [&](Piece p, int s) {
        U64 k = Z.piece[p][s];
        n.key ^= k;
        if (typeOf(p) == PAWN) n.pawnKey ^= k;
        else n.nonPawnKey[colorOf(p)] ^= k;
    };

    n.halfmoves++;
    n.sinceNull++;
    n.captured = EMPTY;
    n.changeCount = 0;
    auto record = [&](Piece p, int a, int b) { n.changes[n.changeCount++] = {p, std::uint8_t(a), std::uint8_t(b)}; };
    if (m.isPromo()) {
        record(pc, from, NO_SQ);
        record(makePiece(us, m.promoType()), NO_SQ, to);
    } else
        record(pc, from, to);
    if (n.ep != NO_SQ) {
        n.key ^= Z.ep[fileOf(n.ep)];
        n.ep = NO_SQ;
    }

    if (m.isCapture()) {
        int cs = flag == EN_PASSANT ? to ^ 8 : to;
        n.captured = board[cs];
        toggle(n.captured, cs);
        record(n.captured, cs, NO_SQ);
        remove(cs);
        n.halfmoves = 0;
    }

    remove(from);
    toggle(pc, from);
    Piece placed = m.isPromo() ? makePiece(us, m.promoType()) : pc;
    put(placed, to);
    toggle(placed, to);

    if (typeOf(pc) == PAWN) {
        n.halfmoves = 0;
        if (flag == DOUBLE_PUSH) {
            int ep = (from + to) / 2;
            if (pawnAtt[us][ep] & pieces(them, PAWN)) {
                n.ep = std::uint8_t(ep);
                n.key ^= Z.ep[fileOf(ep)];
            }
        }
    } else if (flag == CASTLE_K || flag == CASTLE_Q) {
        int rf = flag == CASTLE_K ? to + 1 : to - 2, rt = flag == CASTLE_K ? to - 1 : to + 1;
        Piece rook = board[rf];
        remove(rf);
        put(rook, rt);
        toggle(rook, rf);
        toggle(rook, rt);
        record(rook, rf, rt);
    }

    n.key ^= Z.castling[n.castling];
    n.castling &= std::uint8_t(CASTLE_MASK[from] & CASTLE_MASK[to]);
    n.key ^= Z.castling[n.castling] ^ Z.side;

    stm = them;
    if (us == BLACK) fullmove++;
    n.checkers = attackersTo(king(them), occupied()) & byColor[us];
    st.push_back(n);
}

void Position::unmake(Move m) {
    const Color us = ~stm;
    const int from = m.from(), to = m.to(), flag = m.flag();
    const Piece captured = st.back().captured;
    stm = us;
    if (us == BLACK) fullmove--;

    Piece pc = m.isPromo() ? makePiece(us, PAWN) : board[to];
    remove(to);
    put(pc, from);
    if (captured != EMPTY) put(captured, flag == EN_PASSANT ? to ^ 8 : to);
    if (flag == CASTLE_K || flag == CASTLE_Q) {
        int rf = flag == CASTLE_K ? to + 1 : to - 2, rt = flag == CASTLE_K ? to - 1 : to + 1;
        remove(rt);
        put(makePiece(us, ROOK), rf);
    }
    st.pop_back();
}

void Position::makeNull() {
    State n = st.back();
    if (n.ep != NO_SQ) n.key ^= Z.ep[fileOf(n.ep)];
    n.ep = NO_SQ;
    n.key ^= Z.side;
    n.halfmoves++;
    n.sinceNull = 0;
    n.captured = EMPTY;
    n.changeCount = 0;
    n.changes[0] = {EMPTY, NO_SQ, NO_SQ};
    n.checkers = 0;
    stm = ~stm;
    st.push_back(n);
}

void Position::unmakeNull() {
    stm = ~stm;
    st.pop_back();
}

bool Position::see(Move m, int threshold) const {
    const int from = m.from(), to = m.to(), flag = m.flag();
    if (flag == CASTLE_K || flag == CASTLE_Q) return threshold <= 0;

    int next = typeOf(board[from]);
    int gain = flag == EN_PASSANT ? SEE_VALUE[PAWN] : SEE_VALUE[typeOf(board[to])];
    if (m.isPromo()) {
        next = m.promoType();
        gain += SEE_VALUE[next] - SEE_VALUE[PAWN];
    }
    int balance = gain - threshold;
    if (balance < 0) return false;
    balance -= SEE_VALUE[next];
    if (balance >= 0) return true;

    U64 occ = (occupied() ^ bit(from)) | bit(to);
    if (flag == EN_PASSANT) occ ^= bit(to ^ 8);
    const U64 diag = byType[BISHOP] | byType[QUEEN], orth = byType[ROOK] | byType[QUEEN];
    U64 attackers = attackersTo(to, occ) & occ;
    Color c = ~stm;

    while (true) {
        U64 mine = attackers & byColor[c];
        if (!mine) break;
        int pt = PAWN;
        while (!(mine & byType[pt])) pt++;
        occ ^= bit(lsb(mine & byType[pt]));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) attackers |= bishopAttacks(to, occ) & diag;
        if (pt == ROOK || pt == QUEEN) attackers |= rookAttacks(to, occ) & orth;
        attackers &= occ;
        c = ~c;
        balance = -balance - 1 - SEE_VALUE[pt];
        if (balance >= 0) {
            // A king cannot capture into a defended square.
            if (pt == KING && (attackers & byColor[c])) c = ~c;
            break;
        }
    }
    return c != stm;
}

bool Position::isDraw(int ply) const {
    const State& s = st.back();
    if (s.halfmoves >= 100) {
        if (!s.checkers) return true;
        MoveList ml;
        generateMoves<ALL_MOVES>(*this, ml);
        return ml.size > 0;
    }
    int limit = std::min({s.halfmoves, s.sinceNull, int(st.size()) - 1}), seen = 0;
    for (int i = 4; i <= limit; i += 2)
        if (st[st.size() - 1 - i].key == s.key && (i < ply || ++seen == 2)) return true;

    return popcount(occupied()) <= 3 && !(byType[PAWN] | byType[ROOK] | byType[QUEEN]);
}

bool Position::upcomingRepetition(int ply) const {
    const State& s = st.back();
    const int limit = std::min({s.halfmoves, s.sinceNull, int(st.size()) - 1, ply - 1});
    for (int i = 3; i <= limit; i += 2) {
        const U64 k = s.key ^ stateBack(i).key;
        int j = hash1(k);
        if (cuckooKey[j] != k && cuckooKey[j = hash2(k)] != k) continue;
        if (cuckooMove[j] && !(betweenBB[cuckooMove[j].from()][cuckooMove[j].to()] & occupied())) return true;
    }
    return false;
}

U64 Position::attacks(Color by) const {
    U64 a = pawnAttacksBB(by, pieces(by, PAWN)) | kingAtt[king(by)];
    for (int pt = KNIGHT; pt <= QUEEN; pt++)
        for (U64 b = pieces(by, pt); b;) a |= attacksOf(pt, popLsb(b), occupied());
    return a;
}

std::string Position::moveToUci(Move m) const {
    if (!m) return "0000";
    auto sq = [](int s) { return std::string{char('a' + fileOf(s)), char('1' + rankOf(s))}; };
    std::string s = sq(m.from()) + sq(m.to());
    if (m.isPromo()) s += "?nbrq"[m.promoType()];
    return s;
}

Move Position::parseUci(const std::string& s) const {
    MoveList ml;
    generateMoves<ALL_MOVES>(*this, ml);
    for (Move m : ml)
        if (moveToUci(m) == s) return m;
    return Move{};
}
