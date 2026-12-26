#pragma once
#include <bit>
#include <cstdint>
#include <initializer_list>

using U64 = std::uint64_t;

enum Color : int { WHITE, BLACK };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_TYPE };

// Piece = type | color << 3.
using Piece = std::uint8_t;
constexpr Piece EMPTY = NO_TYPE;
constexpr Piece makePiece(Color c, int pt) { return Piece(pt | c << 3); }
constexpr int typeOf(Piece p) { return p & 7; }
constexpr Color colorOf(Piece p) { return Color(p >> 3); }

// Squares: a1 = 0, b1 = 1, ... h8 = 63.
constexpr int NO_SQ = 64;
constexpr int fileOf(int s) { return s & 7; }
constexpr int rankOf(int s) { return s >> 3; }
constexpr int relSquare(Color c, int s) { return s ^ (c * 56); }
constexpr int relRank(Color c, int s) { return rankOf(relSquare(c, s)); }

enum Castling : int { WK = 1, WQ = 2, BK = 4, BQ = 8 };

// Move layout: from | to << 6 | flag << 12.
enum MoveFlag : int {
    QUIET = 0, DOUBLE_PUSH = 1, CASTLE_K = 2, CASTLE_Q = 3,
    CAPTURE = 4, EN_PASSANT = 5, PROMO = 8, PROMO_CAPTURE = 12
};

struct Move {
    std::uint16_t v = 0;
    constexpr Move() = default;
    constexpr explicit Move(std::uint16_t raw) : v(raw) {}
    constexpr Move(int from, int to, int flag) : v(std::uint16_t(from | to << 6 | flag << 12)) {}
    constexpr int from() const { return v & 63; }
    constexpr int to() const { return v >> 6 & 63; }
    constexpr int flag() const { return v >> 12; }
    constexpr bool isCapture() const { return flag() & 4; }
    constexpr bool isPromo() const { return flag() & 8; }
    constexpr int promoType() const { return KNIGHT + (flag() & 3); }
    // Moves that change material sharply: captures and queen promotions.
    constexpr bool isNoisy() const { return isCapture() || (isPromo() && promoType() == QUEEN); }
    constexpr explicit operator bool() const { return v != 0; }
    constexpr bool operator==(const Move&) const = default;
};

struct MoveList {
    union { Move moves[256]; };  // left uninitialised on purpose: it is built at every node
    int size = 0;
    MoveList() {}
    MoveList(const MoveList& o) { *this = o; }
    MoveList& operator=(const MoveList& o) {
        size = o.size;
        for (int i = 0; i < size; i++) moves[i] = o.moves[i];
        return *this;
    }
    void add(Move m) { moves[size++] = m; }
    Move* begin() { return moves; }
    Move* end() { return moves + size; }
};

// Middlegame and endgame scores packed into one int.
constexpr int S(int mg, int eg) { return int(unsigned(eg) << 16) + mg; }
constexpr int mgOf(int s) { return std::int16_t(std::uint16_t(unsigned(s))); }
constexpr int egOf(int s) { return std::int16_t(std::uint16_t(unsigned(s + 0x8000) >> 16)); }

constexpr int MAX_PLY = 128;
constexpr int INF = 32001;
constexpr int MATE = 32000;
constexpr int MATE_BOUND = MATE - 256;  // any |score| above this is a forced mate
constexpr int NO_EVAL = 32002;

inline int popcount(U64 b) { return std::popcount(b); }
inline int lsb(U64 b) { return std::countr_zero(b); }
inline int popLsb(U64& b) { int s = lsb(b); b &= b - 1; return s; }
constexpr U64 bit(int s) { return 1ULL << s; }
constexpr bool several(U64 b) { return b & (b - 1); }
