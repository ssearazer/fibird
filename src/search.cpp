#include "search.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include "movegen.h"
#include "nnue.h"

namespace {

constexpr int HISTORY_MAX = 16384;
constexpr int CORR_SIZE = 16384, CORR_MAX = 1024, PAWN_HISTORY = 1024;
using ContHistory = std::int16_t[16][64];

void gravity(std::int16_t& h, int bonus) { h += bonus - h * std::abs(bonus) / HISTORY_MAX; }

struct Stack;
int threatIndex(const Stack* ss, Move m);

struct Stack {
    Move move, excluded, killers[2];
    Piece piece = EMPTY;
    int eval = NO_EVAL;
    int pvSize = 0;
    ContHistory* cont = nullptr;
    std::int16_t (*contCorr)[64] = nullptr;
    int cutoffs = 0;
    bool ttPv = false;
    U64 threats = 0;
};

int threatIndex(const Stack* ss, Move m) { return int(ss->threats >> m.from() & 1) * 2 + int(ss->threats >> m.to() & 1); }

std::string formatScore(int v) {
    if (std::abs(v) <= MATE_BOUND) return "cp " + std::to_string(v);
    return "mate " + std::to_string(v > 0 ? (MATE - v + 1) / 2 : -(MATE + v) / 2);
}

}  // namespace

class Worker {
public:
    Worker(Engine& e, int index) : engine(e), p(e.params), id(index) { clear(); }

    void clear() {
        std::memset(history, 0, sizeof history);
        std::memset(captureHistory, 0, sizeof captureHistory);
        std::memset(contHistory, 0, sizeof contHistory);
        std::memset(pawnHistory, 0, sizeof pawnHistory);
        std::memset(contCorr, 0, sizeof contCorr);
        std::memset(pawnCorr, 0, sizeof pawnCorr);
        std::memset(pieceCorr, 0, sizeof pieceCorr);
    }

    void prepare(const Position& root, const Limits& l) {
        pos = root;
        net.reset();
        limits = &l;
        nodes = 0;
        result = {};
        rootMoves.size = 0;
        MoveList legal;
        generateMoves<ALL_MOVES>(pos, legal);
        for (Move m : legal)
            if (l.searchMoves.empty() || std::find(l.searchMoves.begin(), l.searchMoves.end(), m) != l.searchMoves.end())
                rootMoves.add(m);
        if (!rootMoves.size) rootMoves = legal;
    }

    void iterate(bool quiet);

    std::atomic<U64> nodes{0};
    SearchResult result;

private:
    template <bool PV> int search(int alpha, int beta, int depth, int ply, bool cutNode);
    template <bool PV> int qsearch(int alpha, int beta, int ply);
    int aspiration(int depth, int previous);
    bool shouldStop();
    int correctedEval(const Stack* ss, int raw) const;
    void updateCorrection(const Stack* ss, int depth, int diff);
    int quietHistory(const Stack* ss, Move m) const;
    void updateQuiet(Stack* ss, Move m, int bonus);
    void scoreMoves(const MoveList& ml, int* scores, Move ttMove, const Stack* ss) const;
    static Move pick(MoveList& ml, int* scores, int i);
    void makeMove(Stack* ss, Move m);
    void unmakeMove(Move m) {
        net.pop();
        pos.unmake(m);
    }
    void updatePv(int ply, Move m);
    std::string pvString(const std::vector<Move>& pv);
    void report(int depth, int index, int score, Bound bound, const std::vector<Move>& pv);

    std::int16_t& captureEntry(Move m) {
        return captureHistory[pos.at(m.from())][m.to()][typeOf(pos.at(m.to()))];
    }
    std::int16_t captureEntry(Move m) const {
        return captureHistory[pos.at(m.from())][m.to()][typeOf(pos.at(m.to()))];
    }

    Engine& engine;
    const SearchParams& p;
    const int id;
    Position pos;
    nnue::Evaluator net;
    const Limits* limits = nullptr;
    MoveList rootMoves;
    std::vector<Move> rootDone;  // best moves already reported in this MultiPV iteration
    U64 bestMoveNodes = 0;
    int selDepth = 0;

    Stack stack[MAX_PLY + 8];
    Move pv[MAX_PLY + 2][MAX_PLY + 2];
    std::int16_t history[2][4][64][64];  // [side][from attacked, to attacked][from][to]
    std::int16_t captureHistory[16][64][8];
    std::int16_t contHistory[16][64][16][64];
    std::int16_t pawnHistory[PAWN_HISTORY][16][64];
    std::int16_t contCorr[16][64][16][64];
    std::int16_t pawnCorr[2][CORR_SIZE];
    std::int16_t pieceCorr[2][2][CORR_SIZE];
};

bool Worker::shouldStop() {
    if (engine.stopFlag.load(std::memory_order_relaxed)) return true;
    if (id != 0) return false;
    const U64 n = nodes.load(std::memory_order_relaxed);
    if (engine.nodeLimit && n >= engine.nodeLimit) engine.stopFlag = true;
    else if ((n & 1023) == 0 && engine.hardLimit >= 0 && !engine.pondering && engine.elapsed() >= engine.hardLimit)
        engine.stopFlag = true;
    return engine.stopFlag.load(std::memory_order_relaxed);
}

int Worker::correctedEval(const Stack* ss, int raw) const {
    const State& s = pos.state();
    const Color us = pos.side();
    int c = p.corrPawn * pawnCorr[us][s.pawnKey % CORR_SIZE] +
            p.corrPiece * (pieceCorr[us][WHITE][s.nonPawnKey[WHITE] % CORR_SIZE] + pieceCorr[us][BLACK][s.nonPawnKey[BLACK] % CORR_SIZE]);
    if ((ss - 1)->move && (ss - 2)->contCorr) c += p.corrCont * (ss - 2)->contCorr[(ss - 1)->piece][(ss - 1)->move.to()];
    // The score fades as the 50-move counter grows, which encourages progress.
    const int v = raw * (220 - std::min(s.halfmoves, 100)) / 220 + c / 3200;
    return std::clamp(v, -MATE_BOUND + 1, MATE_BOUND - 1);
}

void Worker::updateCorrection(const Stack* ss, int depth, int diff) {
    const State& s = pos.state();
    const Color us = pos.side();
    const int bonus = std::clamp(diff * depth / 8, -CORR_MAX / 4, CORR_MAX / 4);
    auto apply = [&](std::int16_t& h) { h += bonus - h * std::abs(bonus) / CORR_MAX; };
    apply(pawnCorr[us][s.pawnKey % CORR_SIZE]);
    apply(pieceCorr[us][WHITE][s.nonPawnKey[WHITE] % CORR_SIZE]);
    apply(pieceCorr[us][BLACK][s.nonPawnKey[BLACK] % CORR_SIZE]);
    if ((ss - 1)->move && (ss - 2)->contCorr) apply((ss - 2)->contCorr[(ss - 1)->piece][(ss - 1)->move.to()]);
}

int Worker::quietHistory(const Stack* ss, Move m) const {
    const Piece pc = pos.at(m.from());
    int h = 100 * history[pos.side()][threatIndex(ss, m)][m.from()][m.to()];
    if ((ss - 1)->cont) h += p.contWeight1 * (*(ss - 1)->cont)[pc][m.to()];
    if ((ss - 2)->cont) h += p.contWeight2 * (*(ss - 2)->cont)[pc][m.to()];
    if ((ss - 4)->cont) h += p.contWeight4 * (*(ss - 4)->cont)[pc][m.to()];
    h += p.pawnWeight * pawnHistory[pos.state().pawnKey % PAWN_HISTORY][pc][m.to()];
    h /= 100;
    return h;
}

void Worker::updateQuiet(Stack* ss, Move m, int bonus) {
    const Piece pc = pos.at(m.from());
    gravity(history[pos.side()][threatIndex(ss, m)][m.from()][m.to()], bonus);
    gravity(pawnHistory[pos.state().pawnKey % PAWN_HISTORY][pc][m.to()], bonus);
    for (int i : {1, 2, 4})
        if ((ss - i)->cont) gravity((*(ss - i)->cont)[pc][m.to()], bonus);
}

constexpr int GOOD_CAPTURE = 10'000'000, KILLER = 5'000'000, BAD_CAPTURE = -10'000'000;

void Worker::scoreMoves(const MoveList& ml, int* scores, Move ttMove, const Stack* ss) const {
    for (int i = 0; i < ml.size; i++) {
        const Move m = ml.moves[i];
        if (m == ttMove) scores[i] = 1 << 30;
        else if (m.isNoisy()) {
            const int victim = m.flag() == EN_PASSANT ? PAWN : typeOf(pos.at(m.to()));
            scores[i] = GOOD_CAPTURE + SEE_VALUE[victim] * 16 + captureEntry(m) + (m.isPromo() ? 16000 : 0);
        } else if (m.isPromo()) scores[i] = BAD_CAPTURE;
        else if (m == ss->killers[0]) scores[i] = KILLER + 1;
        else if (m == ss->killers[1]) scores[i] = KILLER;
        else scores[i] = quietHistory(ss, m);
    }
}

Move Worker::pick(MoveList& ml, int* scores, int i) {
    int best = i;
    for (int j = i + 1; j < ml.size; j++)
        if (scores[j] > scores[best]) best = j;
    std::swap(ml.moves[i], ml.moves[best]);
    std::swap(scores[i], scores[best]);
    return ml.moves[i];
}

void Worker::makeMove(Stack* ss, Move m) {
    ss->move = m;
    ss->piece = pos.at(m.from());
    ss->cont = &contHistory[ss->piece][m.to()];
    ss->contCorr = contCorr[ss->piece][m.to()];
    pos.make(m);
    net.push();
    engine.tt.prefetch(pos.key());
    nodes.store(nodes.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

void Worker::updatePv(int ply, Move m) {
    Stack* ss = stack + 4 + ply;
    pv[ply][0] = m;
    const int n = (ss + 1)->pvSize;
    std::copy(pv[ply + 1], pv[ply + 1] + n, pv[ply] + 1);
    ss->pvSize = n + 1;
}

template <bool PV>
int Worker::qsearch(int alpha, int beta, int ply) {
    Stack* ss = stack + 4 + ply;
    ss->pvSize = 0;
    if (shouldStop()) return 0;
    if (pos.isDraw(ply)) return 0;
    if (PV) selDepth = std::max(selDepth, ply);
    if (ply >= MAX_PLY) return pos.checkers() ? 0 : correctedEval(ss, net.evaluate(pos));

    TTData tte;
    const bool hit = engine.tt.probe(pos.key(), ply, tte);
    if (!PV && hit && (tte.bound == BOUND_EXACT || tte.bound == (tte.score >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return tte.score;

    const bool inCheck = pos.checkers();
    int raw = NO_EVAL, best = -MATE + ply, futility = -INF;
    if (!inCheck) {
        raw = hit && tte.eval != NO_EVAL ? tte.eval : net.evaluate(pos);
        best = correctedEval(ss, raw);
        if (hit && std::abs(tte.score) < MATE_BOUND && (tte.bound & (tte.score > best ? BOUND_LOWER : BOUND_UPPER)))
            best = tte.score;
        if (best >= beta) {
            if (!hit) engine.tt.store(pos.key(), ply, Move{}, best, raw, 0, BOUND_LOWER, false);
            return best;
        }
        alpha = std::max(alpha, best);
        futility = best + p.qsFutility;
    }

    MoveList ml;
    int scores[256];
    if (inCheck && p.threatHist) ss->threats = pos.attacks(~pos.side());
    if (inCheck) generateMoves<ALL_MOVES>(pos, ml);
    else generateMoves<NOISY_MOVES>(pos, ml);
    if (inCheck && !ml.size) return best;
    scoreMoves(ml, scores, hit ? tte.move : Move{}, ss);

    Move bestMove;
    Bound bound = BOUND_UPPER;
    for (int i = 0; i < ml.size; i++) {
        const Move m = pick(ml, scores, i);
        if (best > -MATE_BOUND) {
            if (inCheck && !m.isNoisy()) break;
            if (!inCheck && !m.isPromo()) {
                const int gain = m.flag() == EN_PASSANT ? SEE_VALUE[PAWN] : SEE_VALUE[typeOf(pos.at(m.to()))];
                if (p.qsRule && futility + gain <= alpha) {
                    best = std::max(best, futility + gain);
                    continue;
                }
                if (futility + (p.qsRule ? 0 : gain) <= alpha && !pos.see(m, 1)) {
                    best = std::max(best, futility);
                    continue;
                }
            }
            if (p.qsCount && !inCheck && i >= 3 && !m.isPromo() && m.to() != (ss - 1)->move.to()) continue;
            if (!pos.see(m, 0)) continue;
        }
        makeMove(ss, m);
        const int score = -qsearch<PV>(-beta, -alpha, ply + 1);
        unmakeMove(m);
        if (engine.stopFlag.load(std::memory_order_relaxed)) return 0;

        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (PV) updatePv(ply, m);
                if (score >= beta) {
                    bound = BOUND_LOWER;
                    break;
                }
                alpha = score;
            }
        }
    }
    engine.tt.store(pos.key(), ply, bestMove, best, raw, 0, bound, hit && tte.pv);
    return best;
}

template <bool PV>
int Worker::search(int alpha, int beta, int depth, int ply, bool cutNode) {
    if (depth <= 0) return qsearch<PV>(alpha, beta, ply);

    Stack* ss = stack + 4 + ply;
    ss->pvSize = 0;
    const bool root = ply == 0, inCheck = pos.checkers();
    const Move excluded = ss->excluded;
    if (shouldStop()) return 0;
    if (PV) selDepth = std::max(selDepth, ply);

    if (!root) {
        if (pos.isDraw(ply)) return 0;
        if (ply >= MAX_PLY) return inCheck ? 0 : correctedEval(ss, net.evaluate(pos));
        alpha = std::max(alpha, -MATE + ply);
        beta = std::min(beta, MATE - ply - 1);
        if (p.upcoming && alpha < 0 && pos.upcomingRepetition(ply)) alpha = 0;
        if (alpha >= beta) return alpha;
    }

    if (p.threatHist && !excluded) ss->threats = pos.attacks(~pos.side());
    TTData tte;
    const bool hit = !excluded && engine.tt.probe(pos.key(), ply, tte);
    const Move ttMove = root && result.best && rootDone.empty() ? result.best : hit ? tte.move : Move{};
    if (!PV && hit && tte.depth >= depth && pos.state().halfmoves < 90 &&
        (tte.bound == BOUND_EXACT || tte.bound == (tte.score >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        if (tte.score >= beta && ttMove && !ttMove.isNoisy() && pos.at(ttMove.from()) != EMPTY &&
            colorOf(pos.at(ttMove.from())) == pos.side())
            updateQuiet(ss, ttMove, std::min(150 * depth, 1500));
        return tte.score;
    }

    // Static evaluation, sharpened by the hash score when its bound allows.
    int raw = NO_EVAL, eval = NO_EVAL;
    if (inCheck) ss->eval = NO_EVAL;
    else if (excluded) eval = ss->eval;
    else {
        raw = hit && tte.eval != NO_EVAL ? tte.eval : net.evaluate(pos);
        eval = ss->eval = correctedEval(ss, raw);
        if (hit && std::abs(tte.score) < MATE_BOUND && (tte.bound & (tte.score > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = tte.score;
    }
    const bool improving = !inCheck && ((ss - 2)->eval != NO_EVAL ? ss->eval > (ss - 2)->eval
                                        : (ss - 4)->eval != NO_EVAL && ss->eval > (ss - 4)->eval);
    (ss + 1)->killers[0] = (ss + 1)->killers[1] = Move{};
    (ss + 1)->excluded = Move{};
    (ss + 2)->cutoffs = 0;
    if (!excluded) ss->ttPv = PV || (hit && tte.pv);

    if (!PV && !inCheck && !excluded) {
        // Reverse futility: the position is already far above beta.
        if (depth <= 8 && eval - p.rfpMargin * depth + p.rfpImproving * improving >= beta && eval < MATE_BOUND)
            return beta > -MATE_BOUND ? (eval + beta) / 2 : eval;

        // Razoring: far below alpha, only tactics can help.
        if (depth <= 3 && eval + p.razorMul * depth + p.razorBase < alpha) {
            const int q = qsearch<false>(alpha, alpha + 1, ply);
            if (q <= alpha) return q;
        }

        // Null move: if passing still beats beta, a real move will too.
        if (depth >= 3 && eval >= beta && ss->eval >= beta - p.nmpMul * depth + p.nmpMargin && (ss - 1)->move &&
            pos.hasPieces(pos.side()) && beta > -MATE_BOUND) {
            const int r = (p.nmpBase + p.nmpDepth * depth + std::min((eval - beta) * 100 / p.nmpEval, 300)) / 100;
            ss->move = Move{};
            ss->piece = EMPTY;
            ss->cont = nullptr;
            ss->contCorr = nullptr;
            pos.makeNull();
            net.push();
            engine.tt.prefetch(pos.key());
            const int score = -search<false>(-beta, -beta + 1, depth - r, ply + 1, !cutNode);
            net.pop();
            pos.unmakeNull();
            if (engine.stopFlag.load(std::memory_order_relaxed)) return 0;
            if (score >= beta) return score > MATE_BOUND ? beta : score;
        }

        // ProbCut: a good capture that beats beta by a margin at reduced depth.
        const int probBeta = beta + p.probMargin;
        if (depth >= 5 && std::abs(beta) < MATE_BOUND && !(hit && tte.depth >= depth - 3 && tte.score < probBeta)) {
            MoveList ml;
            int scores[256];
            generateMoves<NOISY_MOVES>(pos, ml);
            scoreMoves(ml, scores, ttMove, ss);
            for (int i = 0; i < ml.size; i++) {
                const Move m = pick(ml, scores, i);
                if (!pos.see(m, probBeta - ss->eval)) continue;
                makeMove(ss, m);
                int score = -qsearch<false>(-probBeta, -probBeta + 1, ply + 1);
                if (score >= probBeta) score = -search<false>(-probBeta, -probBeta + 1, depth - 4, ply + 1, !cutNode);
                unmakeMove(m);
                if (engine.stopFlag.load(std::memory_order_relaxed)) return 0;
                if (score >= probBeta) {
                    engine.tt.store(pos.key(), ply, m, score, raw, depth - 3, BOUND_LOWER, ss->ttPv);
                    return score;
                }
            }
        }
    }

    // Without a hash move the ordering is poor: search shallower first.
    if (depth >= 4 && !ttMove && !excluded && (PV || cutNode)) depth--;

    MoveList ml;
    int scores[256];
    if (root) ml = rootMoves;
    else generateMoves<ALL_MOVES>(pos, ml);
    if (!ml.size) return inCheck ? -MATE + ply : 0;
    scoreMoves(ml, scores, ttMove, ss);

    int best = -INF, moveCount = 0, quietCount = 0, noisyCount = 0;
    Move bestMove, quiets[64], noisies[32];
    const int alpha0 = alpha;
    bool skipQuiets = false;

    for (int i = 0; i < ml.size; i++) {
        const Move m = pick(ml, scores, i);
        if (m == excluded) continue;
        if (root && std::find(rootDone.begin(), rootDone.end(), m) != rootDone.end()) continue;
        const bool noisy = m.isNoisy();

        // Losing captures are moved behind the quiet moves once they come up.
        if (noisy && m != ttMove && scores[i] > KILLER + 1 && !pos.see(m, -captureEntry(m) / 64 - 20)) {
            scores[i] = BAD_CAPTURE + scores[i] - GOOD_CAPTURE;
            i--;
            continue;
        }
        if (skipQuiets && !noisy) continue;
        moveCount++;

        const int hist = noisy ? captureEntry(m) : quietHistory(ss, m);
        const int d = std::min(depth, 63), n = std::min(moveCount, 63);
        int r = noisy ? p.noisyReduction[d][n] : p.quietReduction[d][n];

        if (!root && best > -MATE_BOUND && pos.hasPieces(pos.side())) {
            const int lmrDepth = std::max(0, depth - r / 1024);
            if (!noisy) {
                if (moveCount * 100 >= (p.lmpBase + p.lmpMul * depth * depth) / (2 - improving)) skipQuiets = true;
                if (!inCheck && lmrDepth <= 7 && ss->eval + p.futBase + p.futMul * lmrDepth + hist / p.futHist <= alpha) {
                    skipQuiets = true;
                    continue;
                }
                if (lmrDepth <= 5 && hist < -p.histPrune * depth) continue;
                if (lmrDepth <= 8 && !pos.see(m, -p.seeQuiet * lmrDepth * lmrDepth)) continue;
            } else if (depth <= 7 && !pos.see(m, -p.seeNoisy * depth - hist / 64))
                continue;
        }

        // Singular extension: the hash move is much better than everything else.
        int extension = 0;
        if (!root && depth >= p.singDepth && m == ttMove && hit && !excluded && tte.depth >= depth - 3 &&
            (tte.bound & BOUND_LOWER) && std::abs(tte.score) < MATE_BOUND && ply < 2 * std::max(result.depth, 8)) {
            const int sBeta = tte.score - p.singMul * depth / 100;
            ss->excluded = m;
            const int score = search<false>(sBeta - 1, sBeta, (depth - 1) / 2, ply, cutNode);
            ss->excluded = Move{};
            if (engine.stopFlag.load(std::memory_order_relaxed)) return 0;
            if (score < sBeta) extension = !PV && score < sBeta - p.singDouble ? 2 : 1;
            else if (sBeta >= beta) return sBeta;
            else if (tte.score >= beta) extension = -2;
            else if (cutNode) extension = -1;
        }

        const U64 nodesBefore = nodes.load(std::memory_order_relaxed);
        makeMove(ss, m);
        const bool givesCheck = pos.checkers();
        const int newDepth = depth - 1 + extension;
        int score = -INF;

        if (depth >= 2 && moveCount > 1 + root) {
            if (noisy) r -= hist * p.lmrNoisyHist / 1024;
            else {
                r -= hist * p.lmrHist / 1024;
                if (m == ss->killers[0] || m == ss->killers[1]) r -= p.lmrKiller;
            }
            if (PV) r -= p.lmrPv;
            if (cutNode) r += p.lmrCut;
            if (!improving) r += p.lmrImproving;
            if (givesCheck) r -= p.lmrCheck;
            if (ss->ttPv) r -= p.lmrTtPv;
            if ((ss + 1)->cutoffs > 3) r += p.lmrCutoffs;
            if (ttMove && ttMove.isNoisy() && !noisy) r += p.lmrTtNoisy;
            const int reduced = std::clamp(newDepth - r / 1024, 1, std::max(1, newDepth));
            score = -search<false>(-alpha - 1, -alpha, reduced, ply + 1, true);
            if (score > alpha && reduced < newDepth) {
                const int full = newDepth + (score > best + p.deeper) - (score < best + p.shallower);
                if (full > reduced) score = -search<false>(-alpha - 1, -alpha, full, ply + 1, !cutNode);
            }
        } else if (!PV || moveCount > 1)
            score = -search<false>(-alpha - 1, -alpha, newDepth, ply + 1, !cutNode);
        if (PV && (moveCount == 1 || score > alpha)) score = -search<true>(-beta, -alpha, newDepth, ply + 1, false);
        unmakeMove(m);
        if (engine.stopFlag.load(std::memory_order_relaxed)) return 0;

        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (PV) updatePv(ply, m);
                if (root) bestMoveNodes = nodes.load(std::memory_order_relaxed) - nodesBefore;
                if (score >= beta) break;
                alpha = score;
                if (p.alphaDrop && !root && depth > 2 && depth < 12 && std::abs(score) < MATE_BOUND) depth--;
            }
        }
        if (m != bestMove) {
            if (noisy) { if (noisyCount < 32) noisies[noisyCount++] = m; }
            else if (quietCount < 64) quiets[quietCount++] = m;
        }
    }
    if (!moveCount) return excluded ? alpha : inCheck ? -MATE + ply : 0;

    if (best >= beta) {
        const int bonus = std::min(p.bonusMul * depth - 80, p.bonusMax), malus = std::min(p.malusMul * depth - 80, p.malusMax);
        ss->cutoffs++;
        if (!bestMove.isNoisy()) {
            if (bestMove != ss->killers[0]) {
                ss->killers[1] = ss->killers[0];
                ss->killers[0] = bestMove;
            }
            updateQuiet(ss, bestMove, bonus);
            for (int i = 0; i < quietCount; i++) updateQuiet(ss, quiets[i], -malus);
        } else
            gravity(captureEntry(bestMove), bonus);
        for (int i = 0; i < noisyCount; i++) gravity(captureEntry(noisies[i]), -malus);
    }

    else if (best <= alpha0 && p.priorBonus && !excluded && (ss - 1)->move && pos.state().captured == EMPTY && !(ss - 1)->move.isPromo()) {
        // Every reply failed low, so the opponent's quiet move was good.
        const int bonus = std::min(p.bonusMul * depth - 80, p.bonusMax) * p.priorBonus / 100;
        const Move prev = (ss - 1)->move;
        gravity(history[~pos.side()][threatIndex(ss - 1, prev)][prev.from()][prev.to()], bonus);
        if ((ss - 2)->cont) gravity((*(ss - 2)->cont)[(ss - 1)->piece][prev.to()], bonus);
    }

    if (!excluded && ply > 0 && best <= alpha0) ss->ttPv |= (ss - 1)->ttPv;
    if (!excluded && !(root && !rootDone.empty())) {
        const Bound bound = best >= beta ? BOUND_LOWER : best > alpha0 ? BOUND_EXACT : BOUND_UPPER;
        engine.tt.store(pos.key(), ply, bestMove, best, raw, depth, bound, ss->ttPv);
        if (!inCheck && std::abs(best) < MATE_BOUND && !(bestMove && bestMove.isNoisy()) &&
            !(bound == BOUND_LOWER && best <= ss->eval) && !(bound == BOUND_UPPER && best >= ss->eval))
            updateCorrection(ss, depth, best - ss->eval);
    }
    return best;
}

int Worker::aspiration(int depth, int previous) {
    int delta = p.delta + std::min(previous * previous / 12000, 60);
    int alpha = -INF, beta = INF, searchDepth = depth;
    if (depth >= 5 && std::abs(previous) < MATE_BOUND) {
        alpha = std::max(previous - delta, -INF);
        beta = std::min(previous + delta, INF);
    }
    while (true) {
        const int score = search<true>(alpha, beta, std::max(1, searchDepth), 0, false);
        if (engine.stopFlag) return score;
        if (score <= alpha) {
            beta = (alpha + beta) / 2;
            alpha = std::max(score - delta, -INF);
            searchDepth = depth;
        } else if (score >= beta) {
            if (rootDone.empty() && stack[4].pvSize) {
                // The new move has already proven better: keep it even if time runs out now.
                result.best = pv[0][0];
                result.ponder = stack[4].pvSize > 1 ? pv[0][1] : Move{};
            }
            beta = std::min(score + delta, INF);
            if (searchDepth > depth - 3 && std::abs(score) < MATE_BOUND) searchDepth--;
        } else
            return score;
        delta += delta / 2;
        if (delta > 600) { alpha = -INF; beta = INF; }
    }
}

std::string Worker::pvString(const std::vector<Move>& line) {
    std::string s;
    for (Move m : line) s += ' ' + pos.moveToUci(m);
    return s;
}

void Worker::report(int depth, int index, int score, Bound bound, const std::vector<Move>& line) {
    const std::int64_t ms = engine.elapsed();
    const U64 total = engine.totalNodes();
    std::printf("info depth %d seldepth %d multipv %d score %s%s nodes %llu nps %llu hashfull %d time %lld pv%s\n",
                depth, selDepth, index, formatScore(score).c_str(), bound == BOUND_LOWER ? " lowerbound" : "",
                static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(total * 1000 / U64(std::max<std::int64_t>(ms, 1))),
                engine.tt.hashfull(), static_cast<long long>(ms), pvString(line).c_str());
    std::fflush(stdout);
}

void Worker::iterate(bool quiet) {
    if (!rootMoves.size) return;
    for (Stack& s : stack) s = Stack{};
    result.best = rootMoves.moves[0];

    const int lines = id == 0 ? std::min(engine.multiPv, rootMoves.size) : 1;
    std::vector<int> scores(std::size_t(lines), 0);
    int stable = 0, previousScore = 0;

    for (int depth = 1; depth <= std::min(limits->depth, MAX_PLY - 1); depth++) {
        // Helper threads skip some depths so that they do not repeat the main thread's work.
        if (id && depth > 3 && ((depth + id) / (1 + id % 3)) % 3 == 0 && depth < limits->depth) continue;
        rootDone.clear();
        selDepth = 0;
        const Move previousBest = result.best;
        const U64 nodesBefore = nodes;

        for (int i = 0; i < lines; i++) {
            stack[4].pvSize = 0;
            const int score = aspiration(depth, scores[std::size_t(i)]);
            const bool aborted = engine.stopFlag;
            const std::vector<Move> line(pv[0], pv[0] + stack[4].pvSize);
            if (aborted) {
                // A move that already beat alpha in the unfinished iteration is still an improvement.
                if (i == 0 && !line.empty() && depth > 1) {
                    result.best = line[0];
                    result.ponder = line.size() > 1 ? line[1] : Move{};
                    if (id == 0 && !quiet) report(depth, 1, result.score, BOUND_LOWER, line);
                }
                break;
            }
            scores[std::size_t(i)] = score;
            if (i == 0 && !line.empty()) {
                result.best = line[0];
                result.ponder = line.size() > 1 ? line[1] : Move{};
                result.score = score;
                result.depth = depth;
            }
            if (id == 0 && !quiet) report(depth, i + 1, score, BOUND_EXACT, line);
            if (!line.empty()) rootDone.push_back(line[0]);
        }
        rootDone.clear();
        if (engine.stopFlag) break;
        if (id != 0) continue;

        stable = result.best == previousBest ? std::min(stable + 1, 8) : 0;
        if (engine.softLimit >= 0 && !engine.pondering) {
            // Think longer when the best move changes, the score drops or the effort is spread out.
            const double effort = double(bestMoveNodes) / double(std::max<U64>(1, nodes - nodesBefore));
            double factor = 1.35 - 0.07 * stable;
            factor *= std::clamp(1.0 + (previousScore - result.score) / 120.0, 0.8, 1.6);
            factor *= std::clamp(1.55 - effort * 0.85, 0.6, 1.5);
            if (rootMoves.size == 1) factor = 0.05;
            if (double(engine.elapsed()) >= double(engine.softLimit) * factor) break;
        }
        previousScore = result.score;
    }
}

Engine::Engine() {
#ifdef __EMSCRIPTEN__
    tt.resize(16);
#else
    tt.resize(64);
#endif
    setThreads(1);
}

Engine::~Engine() {
    stop();
    wait();
}

std::int64_t Engine::elapsed() const {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count();
}

U64 Engine::totalNodes() const {
    U64 n = 0;
    for (const auto& w : workers) n += w->nodes.load(std::memory_order_relaxed);
    return n;
}

void Engine::setTimeLimits(const Limits& l, Color us) {
    softLimit = hardLimit = -1;
    nodeLimit = l.nodes;
    if (l.infinite) return;
    if (l.movetime >= 0) hardLimit = std::max<std::int64_t>(1, l.movetime - moveOverhead / 3);
    if (l.time[us] < 0) return;

    const double left = double(std::max<std::int64_t>(1, l.time[us] - moveOverhead));
    const double inc = double(l.inc[us]);
    const double moves = l.movestogo > 0 ? std::min(l.movestogo, 40) : 24;
    const double base = left / moves + inc * 0.75;
    const double soft = std::min(base, left * 0.5);
    const double hard = std::min(base * 4, left * (l.movestogo == 1 ? 0.9 : 0.4));
    softLimit = std::max<std::int64_t>(1, std::int64_t(soft));
    const std::int64_t h = std::max<std::int64_t>(1, std::int64_t(hard));
    hardLimit = hardLimit >= 0 ? std::min(hardLimit, h) : h;
}

SearchResult Engine::run(const Position& pos, const Limits& limits, bool quiet) {
    tt.newSearch();
    for (auto& w : workers) w->prepare(pos, limits);
    std::vector<std::thread> helpers;
    for (std::size_t i = 1; i < workers.size(); i++) helpers.emplace_back([this, i] { workers[i]->iterate(true); });
    workers[0]->iterate(quiet);

    // In "infinite" and ponder mode bestmove may only follow "stop" or "ponderhit".
#ifndef __EMSCRIPTEN__
    while ((limits.infinite || pondering) && !stopFlag) std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    stopFlag = true;
    for (auto& t : helpers) t.join();
    SearchResult r = workers[0]->result;
    r.nodes = totalNodes();
    return r;
}

void Engine::start(const Position& pos, const Limits& limits) {
    wait();
    startTime = std::chrono::steady_clock::now();
    stopFlag = false;
    pondering = limits.ponder;
    setTimeLimits(limits, pos.side());
    auto task = [this, pos, limits] {
        const SearchResult r = run(pos, limits, false);
        std::string line = "bestmove " + pos.moveToUci(r.best);
        if (r.ponder) {
            // Only offer a ponder move that is legal after the best move.
            Position next = pos;
            next.make(r.best);
            if (next.parseUci(next.moveToUci(r.ponder))) line += " ponder " + next.moveToUci(r.ponder);
        }
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
    };
#ifdef __EMSCRIPTEN__
    task();  // no threads in the browser build: the search blocks its own worker
#else
    thread = std::thread(task);
#endif
}

SearchResult Engine::searchSync(const Position& pos, const Limits& limits, bool quiet) {
    wait();
    startTime = std::chrono::steady_clock::now();
    stopFlag = false;
    setTimeLimits(limits, pos.side());
    return run(pos, limits, quiet);
}

void Engine::wait() {
    if (thread.joinable()) thread.join();
}

void Engine::newGame() {
    wait();
    tt.clear();
    for (auto& w : workers) w->clear();
}

void Engine::setThreads(int n) {
    wait();
    workers.clear();
    for (int i = 0; i < n; i++) workers.push_back(std::make_unique<Worker>(*this, i));
}
