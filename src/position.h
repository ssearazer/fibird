#pragma once
#include <string>
#include <vector>
#include "bitboard.h"

// A piece that moved, appeared (from = NO_SQ) or disappeared (to = NO_SQ).
struct Change {
    Piece piece;
    std::uint8_t from, to;
};

struct State {
    U64 key = 0, pawnKey = 0, nonPawnKey[2] = {0, 0};
    U64 checkers = 0;
    int halfmoves = 0;      // plies since the last capture or pawn move
    int sinceNull = 0;      // plies since the last null move
    std::uint8_t ep = NO_SQ;
    std::uint8_t castling = 0;
    Piece captured = EMPTY;
    std::uint8_t changeCount = 0;
    Change changes[3] = {};  // what the last move did, read by the evaluation network
};

class Position {
public:
    Position() { set(START_FEN); }

    static constexpr const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    // Returns false and leaves the position untouched when the FEN is invalid.
    bool set(const std::string& fen);
    std::string fen() const;

    void make(Move m);
    void unmake(Move m);
    void makeNull();
    void unmakeNull();

    Color side() const { return stm; }
    Piece at(int s) const { return board[s]; }
    U64 occupied() const { return byColor[0] | byColor[1]; }
    U64 pieces(Color c) const { return byColor[c]; }
    U64 pieces(int pt) const { return byType[pt]; }
    U64 pieces(Color c, int pt) const { return byColor[c] & byType[pt]; }
    int moveNumber() const { return fullmove; }
    int king(Color c) const { return lsb(pieces(c, KING)); }
    U64 checkers() const { return st.back().checkers; }
    U64 key() const { return st.back().key; }
    const State& state() const { return st.back(); }
    const State& stateBack(int plies) const { return st[st.size() - 1 - std::size_t(plies)]; }
    bool hasPieces(Color c) const { return pieces(c) & ~(byType[PAWN] | byType[KING]); }

    U64 attackersTo(int s, U64 occ) const;
    bool attacked(int s, Color by, U64 occ) const;

    // Static exchange evaluation: does the move win at least `threshold`?
    bool see(Move m, int threshold) const;

    // Repetition, 50-move rule or insufficient material. `ply` is the distance
    // from the search root: one repetition inside the search tree is enough.
    bool isDraw(int ply) const;

    // Can the side to move reach a position that already occurred inside the search tree?
    bool upcomingRepetition(int ply) const;
    U64 attacks(Color by) const;  // all squares attacked by one side

    std::string moveToUci(Move m) const;
    Move parseUci(const std::string& s) const;

private:
    void put(Piece p, int s);
    void remove(int s);
    void computeKeys();

    U64 byType[6] = {}, byColor[2] = {};
    Piece board[64] = {};
    Color stm = WHITE;
    int fullmove = 1;
    std::vector<State> st;
};

constexpr int SEE_VALUE[7] = {100, 320, 330, 500, 950, 0, 0};

void initZobrist();
