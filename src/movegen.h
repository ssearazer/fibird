#pragma once
#include "position.h"

enum GenType { ALL_MOVES, NOISY_MOVES };  // noisy = captures and queen promotions

// Generates strictly legal moves.
template <GenType G>
void generateMoves(const Position& pos, MoveList& out);

U64 perft(Position& pos, int depth);
