<img src="res/avatar.png" width="96" align="right" alt="">

# Crowply

UCI chess engine in C++20 with its own NNUE evaluation. Play it in the browser: https://crowply.pages.dev

Formerly known as FIBird. The name changed in version 3.0.1, the playing strength did not.

## Strength

Crowply 3 is estimated at about 3600 Elo on the CCRL Blitz scale (3530 to 3630). This is the author's own estimate, not an official rating. It comes from two matches against Stockfish 19, 1 thread each:

| Time control | Games | Wins | Draws | Losses |
|---|---|---|---|---|
| 5+0.05 s | 1000 | 0 | 370 | 630 |
| 30+0.3 s | 294 | 0 | 148 | 146 |

## Download

Binaries are on the Releases page.

| File | CPU |
|---|---|
| `Crowply-3.0.1-windows-x64.exe`, `Crowply-3.0.1-linux-x64` | AVX2 and BMI2 (Intel Haswell, AMD Zen and newer) |
| `Crowply-3.0.1-windows-x64-old-cpu.exe`, `Crowply-3.0.1-linux-x64-old-cpu` | SSE4.2 and POPCNT |
| `crowply.bin` | optional opening book, put it next to the engine |

The network is built into the executable. `bench 13` must print 250541 nodes.

## UCI options

| Option | Default | |
|---|---|---|
| `Hash` | 64 | MB |
| `Threads` | 1 | |
| `MultiPV` | 1 | |
| `Move Overhead` | 30 | ms |
| `Ponder` | false | |
| `OwnBook` | true | **turn off for rating tests**; without `crowply.bin` no book is used |
| `BookFile` | crowply.bin | Polyglot format |
| `Book Depth` | 20 | moves |
| `Best Book Move` | false | always play the book move with the highest weight |

Endgame tablebases and Chess960 are not supported.

## Build

    cmake -B build -DARCH=native && cmake --build build -j

`ARCH` is passed to `-march` (`native`, `x86-64-v3`, `x86-64-v2`). `web/build.sh` makes the browser version with Emscripten.

## How it works

- Search: principal variation search with a shared hash table, null move, late move reductions, singular extensions, correction, continuation and threat history, Lazy SMP. Parameters were tuned by SPSA with `lab`.
- Evaluation: 768 inputs × 4 king zones → 768 per side → pairwise product → 16 → 32 → 1, with 8 output buckets. Trained with `train`, which is in this repository.

## Training data

The network did not learn from Crowply's own games. It was trained on about 1.1 billion positions from public data sets of the Stockfish and Leela Chess Zero communities: `linrock/test80-2022`, `test80-2023`, `test80-2024` and `official-stockfish/master-binpacks` on Hugging Face. The positions and their evaluations are theirs, the network architecture, the trainer and the weights are Crowply's.

The opening book is built from the [Lichess Elite Database](https://database.nikonoel.fr/).

## Licence

GPL-3.0, see [LICENSE](LICENSE). The website in `web/site` includes [Stockfish.js](https://github.com/nmrugg/stockfish.js) (GPL-3.0) and [chess.js](https://github.com/jhlywa/chess.js) (BSD-2-Clause) and the [Geologica](https://fonts.google.com/specimen/Geologica) font (SIL OFL 1.1). Book keys follow the Polyglot format.
