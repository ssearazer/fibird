#!/bin/sh
# Browser build of the engine: web/site/crowply.js + crowply.wasm
cd "$(dirname "$0")/.." && mkdir -p web/site build
od -An -v -tu1 -w32 src/crowply.nnue | sed 's/  */,/g;s/^,//;s/$/,/' > build/network.inc
em++ -std=c++20 -O3 -flto -msimd128 -mssse3 -DNDEBUG -DNETWORK_ARRAY='"../build/network.inc"' \
  src/main.cpp src/book.cpp src/bitboard.cpp src/position.cpp src/movegen.cpp src/nnue.cpp src/tt.cpp src/search.cpp \
  -sALLOW_MEMORY_GROWTH -sINITIAL_MEMORY=33554432 -sTOTAL_STACK=8388608 -sENVIRONMENT=worker \
  -sEXPORTED_FUNCTIONS=_command -sEXPORTED_RUNTIME_METHODS=ccall,FS -sFORCE_FILESYSTEM --no-entry --pre-js web/worker.js -o web/site/crowply.js
