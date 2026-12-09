// =============================================================================
//  03_templates_modern_solutions.cpp: solutions to Part B
// =============================================================================
//  Build:  g++ -std=c++17 -Wall -Wextra -g 03_templates_modern_solutions.cpp -o s3sol
//  Run:    ./s3sol
// =============================================================================

#include <charconv>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

void section(const char* title) { std::cout << "\n=== " << title << " ===\n"; }

// -----------------------------------------------------------------------------
// P1. Generic Union-Find
// -----------------------------------------------------------------------------
template <typename T, typename Hash = std::hash<T>>
class UnionFind {
public:
    void add(const T& x) {
        // try_emplace does nothing if the key exists, and .second tells us
        // whether it inserted. One lookup instead of find-then-insert.
        if (parent_.try_emplace(x, x).second) {
            size_.emplace(x, 1);
            ++components_;
        }
    }

    T find(const T& x) {
        add(x);
        T root = x;
        while (parent_.at(root) != root) root = parent_.at(root);
        // Path compression: point everything on the path directly at the root.
        T cur = x;
        while (cur != root) {
            T next = parent_[cur];
            parent_[cur] = root;
            cur = std::move(next);
        }
        return root;
    }

    bool unite(const T& a, const T& b) {
        T ra = find(a), rb = find(b);
        if (ra == rb) return false;
        if (size_[ra] < size_[rb]) std::swap(ra, rb);  // union by size: attach the smaller tree
        parent_[rb] = ra;
        size_[ra] += size_[rb];
        --components_;
        return true;
    }

    bool connected(const T& a, const T& b) { return find(a) == find(b); }
    std::size_t components() const { return components_; }

private:
    std::unordered_map<T, T, Hash> parent_;
    std::unordered_map<T, std::size_t, Hash> size_;
    std::size_t components_ = 0;
};
// Talking points:
//  * What does T need? Copyable, == / != comparable, and hashable by Hash.
//    The compiler only checks this when it instantiates the template. (C++20
//    concepts let you write that requirement down.)
//  * For dense ints 0..n-1, a vector-based version is much faster. The
//    generic one trades speed for flexibility.

std::pair<int, int> findRedundantConnection(const std::vector<std::pair<int, int>>& edges) {
    UnionFind<int> uf;
    for (const auto& [u, v] : edges)
        if (!uf.unite(u, v)) return {u, v};  // already connected, so this edge closes a cycle
    return {-1, -1};
}

std::size_t countFriendGroups(const std::vector<std::string>& people,
                              const std::vector<std::pair<std::string, std::string>>& friendships) {
    UnionFind<std::string> uf;
    for (const auto& p : people) uf.add(p);
    for (const auto& [a, b] : friendships) uf.unite(a, b);
    return uf.components();
}

struct PairHash {
    std::size_t operator()(const std::pair<int, int>& p) const noexcept {
        // Pack both 32-bit values into one 64-bit key, then hash that.
        // Returning 0 is "correct" but puts every key in ONE bucket, so every
        // operation becomes O(n).
        std::uint64_t key = (std::uint64_t(std::uint32_t(p.first)) << 32) | std::uint32_t(p.second);
        return std::hash<std::uint64_t>{}(key);
    }
};

int numIslands(const std::vector<std::string>& grid) {
    UnionFind<std::pair<int, int>, PairHash> uf;
    const int rows = static_cast<int>(grid.size());
    for (int r = 0; r < rows; ++r) {
        const int cols = static_cast<int>(grid[r].size());
        for (int c = 0; c < cols; ++c) {
            if (grid[r][c] != '1') continue;
            uf.add({r, c});
            // Only look up and left. Those cells were already visited.
            if (r > 0 && grid[r - 1][c] == '1') uf.unite({r, c}, {r - 1, c});
            if (c > 0 && grid[r][c - 1] == '1') uf.unite({r, c}, {r, c - 1});
        }
    }
    return static_cast<int>(uf.components());
}

// -----------------------------------------------------------------------------
// P2. Evaluate RPN
// -----------------------------------------------------------------------------
std::optional<long long> evalRPN(std::string_view expr) {
    std::vector<long long> stack;

    while (true) {
        // Skip spaces.
        auto start = expr.find_first_not_of(' ');
        if (start == std::string_view::npos) break;
        expr.remove_prefix(start);

        // Take one token. substr(0, npos) is fine: it just means "to the end".
        std::string_view tok = expr.substr(0, expr.find(' '));
        expr.remove_prefix(tok.size());

        if (tok.size() == 1 && std::string_view("+-*/").find(tok[0]) != std::string_view::npos) {
            if (stack.size() < 2) return std::nullopt;
            long long b = stack.back(); stack.pop_back();
            long long a = stack.back(); stack.pop_back();
            switch (tok[0]) {
                case '+': stack.push_back(a + b); break;
                case '-': stack.push_back(a - b); break;
                case '*': stack.push_back(a * b); break;
                case '/':
                    if (b == 0) return std::nullopt;
                    stack.push_back(a / b);  // C++ integer division truncates toward zero
                    break;
            }
        } else {
            long long value = 0;
            const char* first = tok.data();
            const char* last = tok.data() + tok.size();
            auto [ptr, ec] = std::from_chars(first, last, value);
            // Both checks matter: "12abc" parses 12 with ec == errc{}, but ptr stops early.
            if (ec != std::errc{} || ptr != last) return std::nullopt;
            stack.push_back(value);
        }
    }

    if (stack.size() != 1) return std::nullopt;  // empty, or leftover operands
    return stack.back();
}
// Talking points:
//  * from_chars vs std::stoll: stoll needs a std::string (an allocation),
//    throws on bad input, and silently accepts "12abc".
//  * Edge case worth mentioning: LLONG_MIN / -1 overflows. In production
//    you'd check for it.

// -----------------------------------------------------------------------------
// P3. stringify
// -----------------------------------------------------------------------------
template <typename> inline constexpr bool always_false = false;

template <typename T> struct is_vector : std::false_type {};
template <typename T, typename A> struct is_vector<std::vector<T, A>> : std::true_type {};

template <typename T> struct is_pair : std::false_type {};
template <typename A, typename B> struct is_pair<std::pair<A, B>> : std::true_type {};

template <typename T> struct is_optional : std::false_type {};
template <typename T> struct is_optional<std::optional<T>> : std::true_type {};

template <typename T>
std::string stringify(const T& x) {
    // ORDER MATTERS: bool and char both satisfy is_integral, so check them first.
    if constexpr (std::is_same_v<T, bool>) {
        return x ? "true" : "false";
    } else if constexpr (std::is_same_v<T, char>) {
        return std::string("'") + x + "'";
    } else if constexpr (std::is_integral_v<T>) {
        return std::to_string(x);
    } else if constexpr (std::is_floating_point_v<T>) {
        std::ostringstream os;
        os << x;
        return os.str();
    } else if constexpr (std::is_convertible_v<const T&, std::string_view>) {
        // Covers std::string, string_view, char arrays (literals) and const char*.
        return "\"" + std::string(std::string_view(x)) + "\"";
    } else if constexpr (is_vector<T>::value) {
        std::string out = "[";
        bool first = true;
        for (const auto& e : x) {
            if (!first) out += ", ";
            first = false;
            // vector<bool> note: x is const, so we iterate const_iterators, and
            // vector<bool>::const_reference is plain `bool`. So e binds to a
            // real bool, not the _Bit_reference proxy. Through a NON-const
            // vector<bool>& you'd get the proxy, and stringify would hit the
            // static_assert.
            out += stringify(e);
        }
        return out + "]";
    } else if constexpr (is_pair<T>::value) {
        return "(" + stringify(x.first) + ", " + stringify(x.second) + ")";
    } else if constexpr (is_optional<T>::value) {
        return x ? stringify(*x) : "nullopt";
    } else {
        static_assert(always_false<T>, "stringify: unsupported type");
        return {};  // unreachable, but keeps every path returning a value
    }
}

template <typename... Ts>
std::string stringifyAll(const Ts&... xs) {
    std::string out;
    bool first = true;
    // A comma fold: for each x, append the separator (except the first time),
    // then the value. The comma operator guarantees left-to-right order.
    ((out += (first ? "" : ", ") + stringify(xs), first = false), ...);
    return out;
}

// =============================================================================
//  TESTS
// =============================================================================
namespace test {
int passed = 0, failed = 0;
void check(bool ok, const char* expr, int line) {
    if (ok) { ++passed; return; }
    ++failed;
    std::cout << "  FAIL (line " << line << "): " << expr << '\n';
}
}  // namespace test
#define CHECK(expr) test::check(static_cast<bool>(expr), #expr, __LINE__)

void run_tests() {
    section("P1 UnionFind");
    {
        UnionFind<int> uf;
        uf.add(1); uf.add(2); uf.add(3); uf.add(3);
        CHECK(uf.components() == 3);
        CHECK(uf.unite(1, 2));
        CHECK(!uf.unite(2, 1));
        CHECK(uf.connected(1, 2));
        CHECK(!uf.connected(1, 3));
        CHECK(uf.components() == 2);
        CHECK(uf.unite(3, 2));
        CHECK(uf.components() == 1);
        CHECK(uf.find(1) == uf.find(3));

        UnionFind<std::string> names;
        names.unite("ann", "bo");
        names.add("cy");
        CHECK(names.components() == 2);
        CHECK(names.connected("bo", "ann"));

        CHECK((findRedundantConnection({{1, 2}, {1, 3}, {2, 3}}) == std::pair{2, 3}));
        CHECK((findRedundantConnection({{1, 2}, {2, 3}, {3, 4}, {1, 4}, {1, 5}}) == std::pair{1, 4}));

        CHECK(countFriendGroups({"ann", "bo", "cy", "di", "ed"},
                                {{"ann", "bo"}, {"bo", "cy"}, {"di", "di"}}) == 3);
        CHECK(countFriendGroups({"solo"}, {}) == 1);

        CHECK(numIslands({"11110", "11010", "11000", "00000"}) == 1);
        CHECK(numIslands({"11000", "11000", "00100", "00011"}) == 3);
        CHECK(numIslands({"000"}) == 0);
        CHECK(numIslands({"101", "010", "101"}) == 5);
    }

    section("P2 evalRPN");
    {
        CHECK(evalRPN("2 1 + 3 *") == 9);
        CHECK(evalRPN("4 13 5 / +") == 6);
        CHECK(evalRPN("10 6 9 3 + -11 * / * 17 + 5 +") == 22);
        CHECK(evalRPN("   3    4  +  ") == 7);
        CHECK(evalRPN("-7 2 /") == -3);
        CHECK(evalRPN("42") == 42);
        CHECK(evalRPN("1 +") == std::nullopt);
        CHECK(evalRPN("1 2") == std::nullopt);
        CHECK(evalRPN("1 0 /") == std::nullopt);
        CHECK(evalRPN("1 x +") == std::nullopt);
        CHECK(evalRPN("12abc") == std::nullopt);
        CHECK(evalRPN("") == std::nullopt);
    }

    section("P3 stringify");
    {
        CHECK(stringify(42) == "42");
        CHECK(stringify(-7L) == "-7");
        CHECK(stringify(true) == "true");
        CHECK(stringify('x') == "'x'");
        CHECK(stringify(2.5) == "2.5");
        CHECK(stringify("hi") == "\"hi\"");
        CHECK(stringify(std::string("str")) == "\"str\"");
        CHECK(stringify(std::string_view("sv")) == "\"sv\"");
        const char* cstr = "ptr";
        CHECK(stringify(cstr) == "\"ptr\"");
        CHECK(stringify(std::vector<int>{1, 2, 3}) == "[1, 2, 3]");
        CHECK(stringify(std::vector<int>{}) == "[]");
        CHECK(stringify(std::vector<std::vector<int>>{{1}, {2, 3}}) == "[[1], [2, 3]]");
        CHECK(stringify(std::pair<int, std::string>{1, "a"}) == "(1, \"a\")");
        CHECK(stringify(std::optional<int>{}) == "nullopt");
        CHECK(stringify(std::optional<int>{5}) == "5");
        CHECK(stringify(std::vector<std::pair<std::string, std::optional<double>>>{
                  {"a", 1.5}, {"b", std::nullopt}}) == "[(\"a\", 1.5), (\"b\", nullopt)]");
        CHECK(stringifyAll(1, "two", 3.5) == "1, \"two\", 3.5");
        CHECK(stringifyAll() == "");
        CHECK(stringify(std::vector<bool>{true, false}) == "[true, false]");
    }

    std::cout << "\n" << test::passed << " passed, " << test::failed << " failed\n";
}

int main() {
    run_tests();
    return test::failed == 0 ? 0 : 1;
}
