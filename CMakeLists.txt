cmake_minimum_required(VERSION 3.16)
project(crowply CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
set(ARCH native CACHE STRING "Target CPU for -march (native, x86-64-v2, x86-64-v3)")

find_package(Threads REQUIRED)
add_library(core STATIC src/bitboard.cpp src/position.cpp src/movegen.cpp src/nnue.cpp src/tt.cpp src/search.cpp)
target_compile_options(core PUBLIC -march=${ARCH} -Wall -Wextra -Wno-missing-braces)
target_compile_definitions(core PRIVATE NETWORK_PATH="${CMAKE_CURRENT_SOURCE_DIR}/src/crowply.nnue")
set_source_files_properties(src/nnue.cpp PROPERTIES OBJECT_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/crowply.nnue)
target_link_libraries(core PUBLIC Threads::Threads)
add_executable(crowply src/main.cpp src/book.cpp)
target_link_libraries(crowply PRIVATE core)
if(WIN32)
  enable_language(RC)
  target_sources(crowply PRIVATE res/crowply.rc)
  # Deep recursion needs more than the default stack; static linking avoids runtime DLLs.
  target_link_options(crowply PRIVATE -static -Wl,--stack,8388608)
endif()

# Developer tools: network training, self-play matches and parameter tuning.
add_executable(train EXCLUDE_FROM_ALL src/train.cpp)
target_compile_options(train PRIVATE -ffast-math)
target_link_libraries(train PRIVATE core)
add_executable(lab EXCLUDE_FROM_ALL src/lab.cpp)
target_link_libraries(lab PRIVATE core)
add_executable(bookmaker EXCLUDE_FROM_ALL src/bookmaker.cpp src/book.cpp)
target_link_libraries(bookmaker PRIVATE core)

# The engine looks for its opening book next to the executable.
add_custom_command(TARGET crowply POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/res/crowply.bin $<TARGET_FILE_DIR:crowply>/crowply.bin)
