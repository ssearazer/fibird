#pragma once
#include <cmath>

// Search constants, tuned by self-play (lab.cpp). X(name, default, min, max)
#define SEARCH_PARAMS(X)            \
    X(lmrBase, 129, 20, 160)         \
    X(lmrDiv, 156, 140, 360)        \
    X(lmrNoisyBase, 65, 0, 120)     \
    X(lmrNoisyDiv, 487, 250, 700)   \
    X(rfpMargin, 64, 30, 140)       \
    X(rfpImproving, 39, 20, 140)    \
    X(razorMul, 140, 80, 400)       \
    X(razorBase, 55, 0, 300)        \
    X(nmpBase, 402, 250, 600)       \
    X(nmpDepth, 54, 15, 55)         \
    X(nmpEval, 209, 80, 400)        \
    X(nmpMul, 18, 0, 40)            \
    X(nmpMargin, 84, 0, 250)       \
    X(probMargin, 140, 80, 320)     \
    X(lmpBase, 853, 100, 900)       \
    X(lmpMul, 145, 50, 180)         \
    X(futBase, 23, 0, 250)          \
    X(futMul, 130, 40, 180)         \
    X(futHist, 65, 50, 400)        \
    X(histPrune, 5332, 1000, 8000)  \
    X(seeQuiet, 23, 8, 60)          \
    X(seeNoisy, 44, 30, 160)        \
    X(singMul, 193, 60, 400)        \
    X(singDouble, 19, 2, 60)        \
    X(lmrHist, 102, 20, 220)        \
    X(lmrNoisyHist, 16, 10, 160)    \
    X(lmrPv, 511, 0, 2500)         \
    X(lmrCut, 980, 300, 3000)      \
    X(lmrImproving, 118, 0, 1500)   \
    X(lmrCheck, 1772, 0, 2000)       \
    X(lmrTtNoisy, 712, 0, 2000)     \
    X(lmrKiller, 1454, 0, 2500)     \
    X(lmrTtPv, 408, 0, 2500)          \
    X(lmrCutoffs, 182, 0, 2000)       \
    X(deeper, 73, 10, 140)          \
    X(shallower, 6, 0, 30)          \
    X(bonusMul, 222, 60, 360)       \
    X(bonusMax, 1777, 600, 3600)    \
    X(malusMul, 348, 60, 360)       \
    X(malusMax, 2974, 600, 3600)    \
    X(priorBonus, 51, 0, 200)        \
    X(contWeight1, 159, 30, 250)    \
    X(contWeight2, 106, 30, 250)    \
    X(contWeight4, 142, 0, 200)       \
    X(pawnWeight, 8, 0, 250)        \
    X(qsFutility, 151, 50, 300)     \
    X(corrPawn, 134, 40, 400)       \
    X(corrPiece, 187, 20, 300)      \
    X(corrCont, 113, 0, 300)          \
    X(delta, 19, 5, 40)             \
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
