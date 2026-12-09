// =============================================================================
//  03_templates_modern.cpp: templates and the C++17 toolbox
// =============================================================================
//
//  Build:  g++ -std=c++17 -Wall -Wextra -g 03_templates_modern.cpp -o s3
//  Run:    ./s3 demo   -> Part A (live-coding demos)
//          ./s3 test   -> Part B (practice tests)
//          ./s3        -> both
//
//  Part A is a script for live coding. Many points here are compile-time
//  ones, so static_assert does a lot of the "printing". A good live move:
//  uncomment a "won't compile" line and read the error together.
//
//  Part B is practice. Solutions are in 03_templates_modern_solutions.cpp.
// =============================================================================

#include <array>
#include <charconv>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

void section(const char* title) { std::cout << "\n=== " << title << " ===\n"; }

// =============================================================================
//  PART A: LIVE CODING
// =============================================================================

// -----------------------------------------------------------------------------
// A1. Function templates: deduction and its limits
// -----------------------------------------------------------------------------
template <typename T>
T maxOf(T a, T b) { return a < b ? b : a; }

// Two type parameters, with the result being their common type.
template <typename A, typename B>
std::common_type_t<A, B> maxMixed(A a, B b) { return a < b ? b : a; }

// A non-type template parameter, deduced from the array's type. (std::size works like this.)
template <typename T, std::size_t N>
constexpr std::size_t arrayLength(const T (&)[N]) { return N; }

void demo_function_templates() {
    section("A1. function templates");
    std::cout << "  maxOf(3, 7)          = " << maxOf(3, 7) << '\n';
    std::cout << "  maxOf<double>(1, 2.5) = " << maxOf<double>(1, 2.5) << "  (explicit T)\n";
    // maxOf(1, 2.5);  // PITFALL: won't compile. T is deduced as int AND double.
    std::cout << "  maxMixed(1, 2.5)     = " << maxMixed(1, 2.5) << '\n';

    int raw[] = {4, 8, 15, 16, 23, 42};
    static_assert(arrayLength(raw) == 6);
    std::cout << "  arrayLength(raw)     = " << arrayLength(raw) << '\n';
    // Templates are instantiated per type, at compile time. Errors show up at
    // the point of use, which is why template error messages are so long.
}

// -----------------------------------------------------------------------------
// A2. Class templates and CTAD (C++17 class template argument deduction)
// -----------------------------------------------------------------------------
template <typename T>
class Stack {
public:
    void push(T x) { items_.push_back(std::move(x)); }
    void pop() { items_.pop_back(); }
    const T& top() const { return items_.back(); }
    bool empty() const { return items_.empty(); }
    std::size_t size() const { return items_.size(); }
private:
    std::vector<T> items_;
};

template <typename T>
struct Box { T value; };          // an aggregate
template <typename T> Box(T) -> Box<T>;  // C++17 needs this deduction guide for aggregates (C++20 doesn't)

void demo_class_templates() {
    section("A2. class templates & CTAD");
    Stack<std::string> s;
    s.push("a");
    s.push("b");
    std::cout << "  Stack top = " << s.top() << ", size = " << s.size() << '\n';

    std::pair p{1, 2.5};           // deduces pair<int, double>
    std::vector v{1, 2, 3};        // deduces vector<int>
    Box b{42};                     // Box<int>, via the deduction guide
    static_assert(std::is_same_v<decltype(p), std::pair<int, double>>);
    static_assert(std::is_same_v<decltype(b), Box<int>>);

    // PITFALL: with braces, the initializer_list constructor wins.
    std::vector v2{v.begin(), v.end()};  // a vector of 2 ITERATORS!
    std::vector v3(v.begin(), v.end());  // vector<int>, a copy of v
    static_assert(std::is_same_v<decltype(v2), std::vector<std::vector<int>::iterator>>);
    static_assert(std::is_same_v<decltype(v3), std::vector<int>>);
    std::cout << "  v2.size() = " << v2.size() << " (iterators), v3.size() = " << v3.size() << '\n';
}

// -----------------------------------------------------------------------------
// A3. Variadic templates, fold expressions, perfect forwarding
// -----------------------------------------------------------------------------
template <typename... Ts>
auto sum(Ts... xs) { return (xs + ... + 0); }  // binary fold with an init value, so sum() == 0

template <typename... Ts>
void printAll(const Ts&... xs) {
    std::cout << "  printAll(" << sizeof...(Ts) << " args):";
    ((std::cout << ' ' << xs), ...);  // fold over the comma operator, runs left to right
    std::cout << '\n';
}

template <typename T, typename... Ts>
bool isOneOf(const T& x, const Ts&... options) { return ((x == options) || ...); }
// Empty-pack rules: (|| ...) is false, (&& ...) is true, (, ...) is void().
// Any other unary fold over an empty pack won't compile. Use the binary form.

// Perfect forwarding: Args&& in a DEDUCED context is a "forwarding reference".
template <typename T, typename... Args>
std::unique_ptr<T> build(Args&&... args) {
    return std::unique_ptr<T>(new T(std::forward<Args>(args)...));  // a homemade make_unique
}
// PITFALL: `template <typename T> void f(std::vector<T>&& v)` is NOT a
// forwarding reference. That's a plain rvalue reference. Only a bare `T&&`
// with T deduced (or `auto&&`) forwards.

void demo_variadic() {
    section("A3. variadic & fold");
    std::cout << "  sum(1, 2, 3, 4) = " << sum(1, 2, 3, 4) << ",  sum() = " << sum() << '\n';
    printAll(1, "two", 3.0, 'c');
    std::cout << "  isOneOf(3, 1, 2, 3) = " << std::boolalpha << isOneOf(3, 1, 2, 3) << '\n';
    auto str = build<std::string>(5, 'x');  // forwards (5, 'x') to string's constructor
    std::cout << "  build<std::string>(5, 'x') = " << *str << '\n';
}

// -----------------------------------------------------------------------------
// A4. if constexpr, type traits, and writing your own trait
// -----------------------------------------------------------------------------
template <typename>
inline constexpr bool always_false = false;  // "dependent false", for static_assert

template <typename T>
std::string describe(const T& x) {
    if constexpr (std::is_same_v<T, bool>)  // PITFALL: bool is integral, so check it FIRST
        return x ? "bool true" : "bool false";
    else if constexpr (std::is_integral_v<T>)
        return "integer " + std::to_string(x);
    else if constexpr (std::is_floating_point_v<T>)
        return "floating " + std::to_string(x);
    else if constexpr (std::is_convertible_v<const T&, std::string_view>)
        return "string \"" + std::string(std::string_view(x)) + "\"";
    else if constexpr (std::is_pointer_v<T>)
        return "a pointer";
    else
        return "something with size " + std::to_string(x.size());  // only compiled if this branch is taken
    // PITFALL: `static_assert(false, "...")` in a discarded branch ALWAYS fires
    // (before C++23). Write static_assert(always_false<T>, "...") instead.
}

// Your own trait, using partial specialization:
template <typename T> struct is_vector : std::false_type {};
template <typename T, typename A> struct is_vector<std::vector<T, A>> : std::true_type {};
template <typename T> inline constexpr bool is_vector_v = is_vector<T>::value;

// Detection idiom: "does T have a .size() member?"
template <typename T, typename = void>
struct has_size : std::false_type {};
template <typename T>
struct has_size<T, std::void_t<decltype(std::declval<const T&>().size())>> : std::true_type {};

void demo_if_constexpr() {
    section("A4. if constexpr & traits");
    std::cout << "  " << describe(true) << '\n'
              << "  " << describe(42) << '\n'
              << "  " << describe(3.5) << '\n'
              << "  " << describe("hi") << '\n'
              << "  " << describe(std::set<int>{1, 2, 3}) << '\n';
    // With a plain `if`, EVERY branch would have to compile for EVERY T, so
    // describe(42) would fail on x.size(). if constexpr throws away the
    // untaken branches.

    static_assert(is_vector_v<std::vector<int>> && !is_vector_v<std::set<int>>);
    static_assert(has_size<std::string>::value && !has_size<int>::value);
    std::cout << "  is_vector / has_size: checked at compile time\n";
}

// -----------------------------------------------------------------------------
// A5. auto and decltype: where the copies hide
// -----------------------------------------------------------------------------
void demo_auto() {
    section("A5. auto pitfalls");
    std::vector<std::string> names{"ada", "alan"};

    auto copy = names[0];         // auto DROPS references and top-level const, so this copies
    auto& ref = names[0];         // a reference
    const auto& cref = names[0];  // a read-only reference (the usual choice for reading)
    ref += "!";
    std::cout << "  copy=" << copy << " cref=" << cref << '\n';

    // PITFALL: spelling out the element type can silently copy.
    std::map<std::string, int> m{{"key", 1}};
    // The element is pair<CONST string, int>. Spelling it without the const
    // makes a temporary copy of every entry. g++/clang -Wall flag this line
    // (-Wrange-loop-construct). That warning IS the lesson, so leave it in.
    for (const std::pair<std::string, int>& kv : m) {
        bool same = static_cast<const void*>(&kv) == static_cast<const void*>(&*m.begin());
        std::cout << "  explicit pair type binds to " << (same ? "the element itself" : "a TEMPORARY COPY") << '\n';
    }
    for (const auto& kv : m) {
        bool same = static_cast<const void*>(&kv) == static_cast<const void*>(&*m.begin());
        std::cout << "  const auto& binds to " << (same ? "the element itself" : "a copy") << '\n';
    }

    // PITFALL: vector<bool> stores bits, so operator[] returns a proxy object.
    std::vector<bool> flags{true, false};
    auto f = flags[0];
    static_assert(!std::is_same_v<decltype(f), bool>);
    std::cout << "  auto from vector<bool>[0] is a proxy, not a bool\n";

    // Brace-init with auto (C++17 rules):
    auto a{1};      // int
    auto b = {1};   // std::initializer_list<int>
    static_assert(std::is_same_v<decltype(a), int>);
    static_assert(std::is_same_v<decltype(b), std::initializer_list<int>>);

    // decltype(auto) keeps the exact type, references included.
    decltype(auto) r = (names[1]);  // std::string&
    static_assert(std::is_same_v<decltype(r), std::string&>);
}

// -----------------------------------------------------------------------------
// A6. Structured bindings, optional, variant, string_view
// -----------------------------------------------------------------------------
struct Point { int x, y; };

std::optional<std::size_t> findIndex(const std::vector<int>& v, int target) {
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i] == target) return i;
    return std::nullopt;
}

// The "overloaded" helper: build one visitor out of several lambdas.
template <class... Fs> struct overloaded : Fs... { using Fs::operator()...; };
template <class... Fs> overloaded(Fs...) -> overloaded<Fs...>;  // needed in C++17

void demo_vocabulary_types() {
    section("A6. structured bindings / optional / variant / string_view");

    auto [x, y] = Point{3, 4};
    std::set<int> s;
    auto [pos, inserted] = s.insert(5);
    std::cout << "  Point -> x=" << x << " y=" << y << "; inserted=" << std::boolalpha
              << inserted << " at " << *pos << '\n';

    // optional: "a value, or nothing". Clearer than returning -1 or a bool + out-param.
    std::vector<int> v{4, 7, 9};
    if (auto idx = findIndex(v, 7))  // converts to bool
        std::cout << "  found 7 at " << *idx << '\n';
    std::cout << "  find 100 -> " << findIndex(v, 100).value_or(999) << " (value_or)\n";
    // PITFALL: *opt on an empty optional is UB. opt.value() throws bad_optional_access.

    // variant: a type-safe union. visit dispatches on whichever type it currently holds.
    using Value = std::variant<int, double, std::string>;
    std::vector<Value> values{42, 3.14, std::string("hi")};
    for (const auto& val : values) {
        std::visit(overloaded{
                       [](int i) { std::cout << "  int " << i << '\n'; },
                       [](double d) { std::cout << "  double " << d << '\n'; },
                       [](const std::string& str) { std::cout << "  string " << str << '\n'; },
                   },
                   val);
    }
    std::cout << "  holds double? " << std::holds_alternative<double>(values[1])
              << ", get_if<int> on [1] -> " << (std::get_if<int>(&values[1]) ? "ptr" : "nullptr") << '\n';

    // string_view: a non-owning (pointer, length) view. substr doesn't allocate.
    std::string_view sv = "hello world";
    std::string_view word = sv.substr(0, 5);
    std::cout << "  string_view word = " << word << '\n';
    // PITFALL: the view does NOT keep the characters alive.
    //   std::string_view bad = std::string("temp");  // the temporary dies at the ';'
    //   std::string_view f() { std::string s = "x"; return s; }  // dangles
    // PITFALL: string_view isn't null-terminated, so never pass .data() to C APIs.
}

// -----------------------------------------------------------------------------
// A7. constexpr: run it at compile time
// -----------------------------------------------------------------------------
constexpr long long factorial(int n) { return n <= 1 ? 1 : n * factorial(n - 1); }

constexpr auto kSquares = [] {  // C++17: lambdas can be constexpr
    std::array<int, 10> a{};
    for (int i = 0; i < 10; ++i) a[i] = i * i;
    return a;
}();

void demo_constexpr() {
    section("A7. constexpr");
    static_assert(factorial(10) == 3628800);
    static_assert(kSquares[9] == 81);
    std::cout << "  factorial(10) and the squares table were computed by the compiler\n";
    int n = 5;
    std::cout << "  factorial(n) with runtime n = " << factorial(n) << " (constexpr also works at runtime)\n";
}

// =============================================================================
//  PART B: PRACTICE
// =============================================================================

// -----------------------------------------------------------------------------
// P1. A generic Union-Find (Disjoint Set Union)
// -----------------------------------------------------------------------------
// Make this work for ANY hashable T (int, std::string, a pair with a custom hash...).
//   * add(x):          add x as a singleton set (no-op if it's already there)
//   * find(x):         the representative of x's set. Adds x if unknown. Use
//                      path compression.
//   * unite(a, b):     merge the two sets. Return false if they were already
//                      merged. Use union by size.
//   * connected(a, b): are a and b in the same set?
//   * components():    the number of disjoint sets
// Hint: std::unordered_map<T, T, Hash> parent_; std::unordered_map<T, std::size_t, Hash> size_;
template <typename T, typename Hash = std::hash<T>>
class UnionFind {
public:
    void add(const T& x) {
        // TODO
        (void)x;
    }
    T find(const T& x) {
        // TODO
        return x;
    }
    bool unite(const T& a, const T& b) {
        // TODO
        (void)a; (void)b;
        return false;
    }
    bool connected(const T& a, const T& b) { return find(a) == find(b); }
    std::size_t components() const {
        // TODO
        return 0;
    }

private:
    // TODO: members
};

// (a) Redundant Connection (LeetCode 684): an undirected graph that started
//     as a tree with one extra edge added. Return the edge that closes a
//     cycle (the last such edge in the input).
std::pair<int, int> findRedundantConnection(const std::vector<std::pair<int, int>>& edges) {
    // TODO: UnionFind<int>
    (void)edges;
    return {-1, -1};
}

// (b) Count friend groups. Everyone in `people` is in exactly one group,
//     even with no friendships. Friendship is transitive.
std::size_t countFriendGroups(const std::vector<std::string>& people,
                              const std::vector<std::pair<std::string, std::string>>& friendships) {
    // TODO: UnionFind<std::string>
    (void)people; (void)friendships;
    return 0;
}

// (c) Number of Islands (LeetCode 200) with UnionFind<std::pair<int,int>, PairHash>.
//     (BFS/DFS is simpler for this problem. The point here is the custom-hash
//     template argument.)
struct PairHash {
    std::size_t operator()(const std::pair<int, int>& p) const noexcept {
        // TODO: combine both ints into one good hash.
        // (Returning 0 "works". Why is it a terrible idea?)
        (void)p;
        return 0;
    }
};
int numIslands(const std::vector<std::string>& grid) {
    // TODO: '1' is land, '0' is water, 4-directional adjacency
    (void)grid;
    return 0;
}

// -----------------------------------------------------------------------------
// P2. Evaluate Reverse Polish Notation (LeetCode 150), the C++17 way
// -----------------------------------------------------------------------------
// The input is one string_view of space-separated tokens (spaces may repeat).
// Tokens are + - * / or integers (which may be negative, like "-3").
// Division truncates toward zero.
// Return std::nullopt for malformed input: an unknown token, too few
// operands, leftover operands, an empty expression, or division by zero.
//
// The C++ part:
//   * Tokenize WITHOUT creating any std::string: find, substr and
//     remove_prefix on the string_view.
//   * Parse numbers with std::from_chars (<charconv>). It doesn't throw or
//     allocate, and you need to check BOTH the error code and that it
//     consumed the whole token.
std::optional<long long> evalRPN(std::string_view expr) {
    // TODO
    (void)expr;
    return std::nullopt;
}

// -----------------------------------------------------------------------------
// P3. stringify: if constexpr + your own traits + recursion + a fold
// -----------------------------------------------------------------------------
// One function template that turns these into strings:
//   bool                  -> "true" / "false"
//   char                  -> 'x'          (in single quotes)
//   other integers        -> "42"
//   floating point        -> what `std::ostringstream << x` produces ("2.5")
//   string-like           -> "\"hi\""     (in double quotes). Covers
//                            std::string, std::string_view, string literals, const char*
//   std::vector<T>        -> "[1, 2, 3]"  (recursive; empty is "[]")
//   std::pair<A, B>       -> "(1, \"a\")"  (recursive)
//   std::optional<T>      -> "nullopt" or stringify(*x)
//   anything else         -> a compile error, via static_assert(always_false<T>, ...)
//
// You'll need is_vector / is_pair / is_optional traits (see A4 for the pattern).
// Watch the ORDER of your checks. Which of these types also count as integral?
template <typename T>
std::string stringify(const T& x) {
    // TODO
    (void)x;
    return "";
}

// stringifyAll(1, "two", 3.5) -> "1, \"two\", 3.5"   (and stringifyAll() -> "")
// Use a fold expression.
template <typename... Ts>
std::string stringifyAll(const Ts&... xs) {
    // TODO
    ((void)xs, ...);
    return "";
}

// =============================================================================
//  TESTS (no need to edit below this line)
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
        names.unite("ann", "bo");  // auto-adds both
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
        // Discussion: after A5's vector<bool> proxy pitfall, why does this
        // one just work? (Hint: what is vector<bool>::const_reference?)
        CHECK(stringify(std::vector<bool>{true, false}) == "[true, false]");
    }

    std::cout << "\n" << test::passed << " passed, " << test::failed << " failed\n";
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "demo" || mode == "all") {
        demo_function_templates();
        demo_class_templates();
        demo_variadic();
        demo_if_constexpr();
        demo_auto();
        demo_vocabulary_types();
        demo_constexpr();
    }
    if (mode == "test" || mode == "all") run_tests();
    return test::failed == 0 ? 0 : 1;
}
