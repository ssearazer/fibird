#pragma once
#include <cmath>

// Search constants, tuned by self-play (lab.cpp). X(name, default, min, max)
#define SEARCH_PARAMS(X)            \
    X(lmrBase, 128, 20, 160)         \
    X(lmrDiv, 157, 140, 360)        \
    X(lmrNoisyBase, 44, 0, 120)     \
    X(lmrNoisyDiv, 474, 250, 700)   \
    X(rfpMargin, 87, 30, 140)       \
    X(rfpImproving, 40, 20, 140)    \
    X(razorMul, 119, 80, 400)       \
    X(razorBase, 93, 0, 300)        \
    X(nmpBase, 402, 250, 600)       \
    X(nmpDepth, 49, 15, 55)         \
    X(nmpEval, 201, 80, 400)        \
    X(nmpMul, 24, 0, 40)            \
    X(nmpMargin, 85, 0, 250)       \
    X(probMargin, 109, 80, 320)     \
    X(lmpBase, 711, 100, 900)       \
    X(lmpMul, 119, 50, 180)         \
    X(futBase, 1, 0, 250)          \
    X(futMul, 117, 40, 180)         \
    X(futHist, 52, 50, 400)        \
    X(histPrune, 6235, 1000, 8000)  \
    X(seeQuiet, 22, 8, 60)          \
    X(seeNoisy, 48, 30, 160)        \
    X(singMul, 131, 60, 400)        \
    X(singDouble, 18, 2, 60)        \
    X(lmrHist, 122, 20, 220)        \
    X(lmrNoisyHist, 26, 10, 160)    \
    X(lmrPv, 520, 0, 2500)         \
    X(lmrCut, 665, 300, 3000)      \
    X(lmrImproving, 42, 0, 1500)   \
    X(lmrCheck, 1850, 0, 2000)       \
    X(lmrTtNoisy, 540, 0, 2000)     \
    X(lmrKiller, 1596, 0, 2500)     \
    X(lmrTtPv, 276, 0, 2500)          \
    X(lmrCutoffs, 650, 0, 2000)       \
    X(deeper, 93, 10, 140)          \
    X(shallower, 5, 0, 30)          \
    X(bonusMul, 182, 60, 360)       \
    X(bonusMax, 1416, 600, 3600)    \
    X(malusMul, 322, 60, 360)       \
    X(malusMax, 3102, 600, 3600)    \
    X(priorBonus, 23, 0, 200)        \
    X(contWeight1, 126, 30, 250)    \
    X(contWeight2, 71, 30, 250)    \
    X(contWeight4, 163, 0, 200)       \
    X(pawnWeight, 0, 0, 250)        \
    X(qsFutility, 206, 50, 300)     \
    X(corrPawn, 119, 40, 400)       \
    X(corrPiece, 166, 20, 300)      \
    X(corrCont, 116, 0, 300)          \
    X(delta, 13, 5, 40)             \
    X(singDepth, 7, 4, 9)           \
    X(qsRule, 0, 0, 1)              \
    X(qsCount, 1, 0, 1)             \
    X(alphaDrop, 0, 0, 1)           \
    X(upcoming, 1, 0, 1)            \
    X(threatHist, 1, 0, 1)

struct SearchParams {
#define X(name, value, lo, hi) int name = value;
    SEARCH_PARAMS(X)
#undef X
    int quietReduction[64][64] = {}, noisyReduction[64][64] = {};

    SearchParams() { rebuild(); }
    void rebuild() {
        for (int d = 1; d < 64; d++)
            for (int m = 1; m < 64; m++) {
                const double l = std::log(d) * std::log(m);
                quietReduction[d][m] = int(1024 * (lmrBase / 100.0 + l * 100 / lmrDiv));
                noisyReduction[d][m] = int(1024 * (lmrNoisyBase / 100.0 + l * 100 / lmrNoisyDiv));
            }
    }
};
