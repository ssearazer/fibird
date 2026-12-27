// Developer tool, not part of the engine: builds the opening book.
//   bookmaker pack <out.games>                       PGN on stdin -> compact games
//   bookmaker tree <games> <min games> <out.epd>     popular positions to be analysed
//   bookmaker reach <games> <min games> <evals> <out.epd>   positions the book can lead to
//   bookmaker book <games> <min games> <evals> <out.bin>
// <evals> has a line "key score" per position of the tree, the score in centipawns for the side to move.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include "book.h"
#include "movegen.h"

namespace {

constexpr int PLIES = 40;
struct Game { std::uint16_t moves[PLIES]; std::int8_t result; std::uint8_t plies; };

Move parseSan(const Position& pos, std::string s) {
    while (!s.empty() && std::strchr("+#!?", s.back())) s.pop_back();
    MoveList legal;
    generateMoves<ALL_MOVES>(pos, legal);
    if (s == "O-O" || s == "O-O-O") {
        for (Move m : legal) if (m.flag() == (s.size() == 3 ? CASTLE_K : CASTLE_Q)) return m;
        return Move{};
    }
    int promo = 0;
    if (const auto eq = s.find('='); eq != std::string::npos && eq + 1 < s.size()) {
        promo = int(std::string("PNBRQ").find(s[eq + 1]));
        s.resize(eq);
    }
    int type = PAWN;
    std::size_t at = 0;
    if (!s.empty()) if (const auto p = std::string("PNBRQK").find(s[0]); p != std::string::npos) { type = int(p); at = 1; }
    if (s.size() < at + 2) return Move{};
    const int to = (s[s.size() - 1] - '1') * 8 + s[s.size() - 2] - 'a';
    int file = -1, rank = -1;
    for (std::size_t i = at; i + 2 < s.size(); i++) {
        if (s[i] >= 'a' && s[i] <= 'h') file = s[i] - 'a';
        else if (s[i] >= '1' && s[i] <= '8') rank = s[i] - '1';
    }
    for (Move m : legal)
        if (m.to() == to && typeOf(pos.at(m.from())) == type && (file < 0 || fileOf(m.from()) == file) &&
            (rank < 0 || rankOf(m.from()) == rank) && (m.isPromo() ? m.promoType() == promo : !promo))
            return m;
    return Move{};
}

void pack(const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::app);
    std::string line, text, word;
    std::size_t games = 0;
    bool custom = false;
    auto flush = [&] {
        if (text.empty()) return;
        Game g{};
        const auto end = text.find_last_not_of(" \r\n");
        const std::string tail = text.substr(0, end + 1);
        g.result = tail.ends_with("1-0") ? 2 : tail.ends_with("0-1") ? 0 : tail.ends_with("1/2-1/2") ? 1 : -1;
        if (g.result >= 0 && !custom) {
            Position pos;
            int depth = 0;
            for (std::size_t i = 0; i < text.size() && g.plies < PLIES;) {
                const char c = text[i];
                if (c == '{' || c == '(') { depth++; i++; continue; }
                if (c == '}' || c == ')') { depth--; i++; continue; }
                if (depth || c == ' ' || c == '.' || (c >= '0' && c <= '9')) { i++; continue; }
                std::size_t j = i;
                while (j < text.size() && text[j] != ' ' && text[j] != '{') j++;
                const Move m = parseSan(pos, text.substr(i, j - i));
                if (!m) break;
                g.moves[g.plies++] = m.v;
                pos.make(m);
                i = j;
            }
            if (g.plies >= 10) {
                out.write(reinterpret_cast<const char*>(&g), sizeof g);
                games++;
            }
        }
        text.clear();
        custom = false;
    };
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line[0] == '[') {
            flush();
            if (line.starts_with("[FEN") || line.starts_with("[SetUp")) custom = true;
        } else if (!line.empty()) text += line + ' ';
    }
    flush();
    std::printf("%zu games\n", games);
}

struct Node {
    std::uint32_t games = 0;
    float score = NAN, value = NAN;
    bool done = false;
};
struct Edge { std::uint16_t move = 0; std::uint32_t games = 0, points = 0; U64 to = 0; };
struct Tree {
    std::unordered_map<U64, Node> nodes;
    std::unordered_map<U64, std::vector<Edge>> edges;
};

std::vector<Game> read(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    std::vector<Game> g(std::size_t(in.tellg()) / sizeof(Game));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(g.data()), std::streamsize(g.size() * sizeof(Game)));
    return g;
}

// Collects positions met in at least `least` games and the moves between them.
Tree grow(const std::vector<Game>& games, unsigned least, const std::function<void(const Position&, U64)>& onNode) {
    // The first pass counts hashes in a small table, so that rare positions never reach the maps.
    std::vector<std::uint8_t> sketch(1u << 30);
    Tree t;
    for (int pass = 0; pass < 2; pass++)
        for (const Game& g : games) {
            Position pos;
            U64 key = Book::key(pos);
            for (int i = 0; i < g.plies; i++) {
                if (!pass) {
                    std::uint8_t& c = sketch[key >> 34];
                    if (c < 255) c++;
                } else if (sketch[key >> 34] < least) break;
                const bool white = pos.side() == WHITE;
                Node* n = pass ? &t.nodes[key] : nullptr;
                if (n && ++n->games == least) onNode(pos, key);
                pos.make(Move(g.moves[i]));
                const U64 next = Book::key(pos);
                if (pass) {
                    auto& list = t.edges[key];
                    const std::uint16_t code = g.moves[i];
                    auto e = std::find_if(list.begin(), list.end(), [&](const Edge& x) { return x.move == code; });
                    if (e == list.end()) { list.push_back({code, 0, 0, next}); e = list.end() - 1; }
                    e->games++;
                    e->points += unsigned(white ? g.result : 2 - g.result);
                }
                key = next;
            }
        }
    return t;
}

// Reads the analysis and backs the scores up the tree: the mean of the position's own score and its best continuation.
void backUp(Tree& t, unsigned least, const std::string& evals) {
    std::ifstream in(evals);
    U64 key;
    for (float s; in >> key >> s;)
        if (auto n = t.nodes.find(key); n != t.nodes.end()) n->second.score = s;
    std::function<float(U64, int)> value = [&](U64 k, int depth) -> float {
        const auto it = t.nodes.find(k);
        if (it == t.nodes.end() || it->second.games < least || std::isnan(it->second.score)) return NAN;
        Node& n = it->second;
        if (n.done) return n.value;
        n.done = true;
        n.value = n.score;
        float best = NAN;
        if (depth < PLIES)
            for (const Edge& e : t.edges[k]) {
                const float v = -value(e.to, depth + 1);
                if (!std::isnan(v) && (std::isnan(best) || v > best)) best = v;
            }
        if (!std::isnan(best)) n.value = (n.score + best) / 2;
        return n.value;
    };
    value(Book::key(Position()), 0);
    for (auto& [k, n] : t.nodes) value(k, 0);
}

// Moves worth playing: within `margin` centipawns of the best score of the position.
std::vector<std::pair<const Edge*, float>> candidates(const Tree& t, U64 key, unsigned least, float margin, float& best) {
    std::vector<std::pair<const Edge*, float>> list;
    const auto n = t.nodes.find(key);
    const auto edges = t.edges.find(key);
    if (n == t.nodes.end() || edges == t.edges.end() || n->second.games < least || std::isnan(n->second.score)) return list;
    // Moves are compared with each other; the position's own score only rules out nodes where the book misses the best move.
    best = -1e9f;
    for (const Edge& e : edges->second)
        if (const auto c = t.nodes.find(e.to); c != t.nodes.end() && c->second.done && !std::isnan(c->second.value)) {
            best = std::max(best, -c->second.value);
            list.emplace_back(&e, -c->second.value);
        }
    std::erase_if(list, [&](auto& c) { return best - c.second > margin; });
    if (margin < 1e5f && n->second.score - best > 30) list.clear();
    return list;
}

// Positions the engine can meet when it follows the book as either side and the opponent plays anything popular.
void reach(Tree t, unsigned least, const std::string& evals, const std::string& path) {
    backUp(t, least, evals);
    std::ofstream out(path);
    std::unordered_map<U64, int> seen;
    std::function<void(Position&, U64, Color)> walk = [&](Position& pos, U64 key, Color us) {
        int& mark = seen[key];
        if (mark & (1 << us)) return;
        if (!mark) out << key << ' ' << pos.fen() << '\n';
        mark |= 1 << us;
        float best = 0;
        for (auto& [e, v] : candidates(t, key, least, pos.side() == us ? 25.0f : 1e6f, best)) {
            const Move m(e->move);
            pos.make(m);
            walk(pos, e->to, us);
            pos.unmake(m);
        }
    };
    for (Color us : {WHITE, BLACK}) {
        Position pos;
        walk(pos, Book::key(pos), us);
    }
    std::printf("%zu positions\n", seen.size());
}

void makeBook(const Tree& source, unsigned least, const std::string& evals, const std::string& path) {
    Tree t = source;
    backUp(t, least, evals);

    struct Out { U64 key; std::uint16_t move, weight; };
    std::vector<Out> out;
    std::size_t positions = 0;
    for (auto& [k, n] : t.nodes) {
        struct Choice { const Edge* e; float loss; double weight; };
        std::vector<Choice> choices;
        float best = 0;
        for (auto& [e, v] : candidates(t, k, least, 12, best)) choices.push_back({e, best - v, 0});
        // Bad positions are left to the search.
        if (choices.empty() || best < -75) continue;
        double top = 0;
        for (Choice& c : choices) {
            const double points = (c.e->points + 20.0) / (2.0 * c.e->games + 40);
            if (c.e->games * 50 >= n.games && points > 0.40)
                c.weight = std::pow(double(c.e->games), 0.75) * std::exp(-c.loss / 5.0) * std::pow(points * 2, 2);
            top = std::max(top, c.weight);
        }
        if (top <= 0) continue;
        bool any = false;
        for (const Choice& c : choices) {
            const int w = int(std::lround(1000 * c.weight / top));
            if (w < 30) continue;
            out.push_back({k, Book::encode(Move(c.e->move)), std::uint16_t(w)});
            any = true;
        }
        positions += any;
    }
    std::sort(out.begin(), out.end(), [](const Out& a, const Out& b) { return a.key != b.key ? a.key < b.key : a.weight > b.weight; });
    std::ofstream file(path, std::ios::binary);
    for (const Out& o : out) {
        unsigned char r[16] = {};
        for (int i = 0; i < 8; i++) r[i] = std::uint8_t(o.key >> (56 - 8 * i));
        r[8] = std::uint8_t(o.move >> 8); r[9] = std::uint8_t(o.move);
        r[10] = std::uint8_t(o.weight >> 8); r[11] = std::uint8_t(o.weight);
        file.write(reinterpret_cast<const char*>(r), 16);
    }
    std::printf("%zu positions, %zu moves\n", positions, out.size());
}

}  // namespace

int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    std::ios::sync_with_stdio(false);
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "pack" && argc == 3) pack(argv[2]);
    else if (mode == "tree" && argc == 5) {
        std::ofstream out(argv[4]);
        const unsigned least = unsigned(std::atoi(argv[3]));
        std::size_t n = 0;
        grow(read(argv[2]), least, [&](const Position& p, U64 k) { out << k << ' ' << p.fen() << '\n'; n++; });
        std::printf("%zu positions\n", n);
    } else if (mode == "reach" && argc == 6) {
        const unsigned least = unsigned(std::atoi(argv[3]));
        reach(grow(read(argv[2]), least, [](const Position&, U64) {}), least, argv[4], argv[5]);
    } else if (mode == "book" && argc == 6) {
        const unsigned least = unsigned(std::atoi(argv[3]));
        makeBook(grow(read(argv[2]), least, [](const Position&, U64) {}), least, argv[4], argv[5]);
    } else {
        std::fprintf(stderr, "usage: bookmaker pack | tree | book (see the comment in bookmaker.cpp)\n");
        return 1;
    }
}
