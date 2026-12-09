// =============================================================================
//  01_stl_algorithms.cpp: STL containers, <algorithm>, and lambdas (C++17)
// =============================================================================
//
//  Build:  g++ -std=c++17 -Wall -Wextra -g 01_stl_algorithms.cpp -o s1
//  Run:    ./s1 demo   -> Part A (live-coding demos)
//          ./s1 test   -> Part B (practice tests)
//          ./s1        -> both
//
//  Part A is a script for live coding. Each demo_* function covers one idea.
//  Type it while talking through the comments, run it, and stop at each
//  PITFALL (those are the things people actually get wrong).
//
//  Part B is practice. Fill in every TODO and run `./s1 test` until it's all
//  green. Solutions are in 01_stl_algorithms_solutions.cpp.
// =============================================================================

#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cstdint>
#include <queue>
#include <functional>

// ---------- tiny helpers ------------------------------------------------------
template <typename Container>
void print(const char* label, const Container& c) {
    std::cout << label << ": [";
    bool first = true;
    for (const auto& x : c) {
        std::cout << (first ? "" : ", ") << x;
        first = false;
    }
    std::cout << "]\n";
}

void section(const char* title) { std::cout << "\n=== " << title << " ===\n"; }

// =============================================================================
//  PART A: LIVE CODING
// =============================================================================

// -----------------------------------------------------------------------------
// A1. vector: size vs capacity, reserve vs resize, emplace, invalidation
// -----------------------------------------------------------------------------
void demo_vector() {
    section("A1. vector");

    // Capacity grows geometrically (usually x2 in libstdc++), which is why
    // push_back is *amortized* O(1).
    std::vector<int> v;
    std::size_t lastCap = v.capacity();
    for (int i = 0; i < 20; ++i) {
        v.push_back(i);
        if (v.capacity() != lastCap) {
            std::cout << "  size " << v.size() << " -> capacity " << v.capacity() << '\n';
            lastCap = v.capacity();
        }
    }

    // reserve() allocates but creates no elements. resize() creates elements.
    std::vector<int> a; a.reserve(5);
    std::vector<int> b; b.resize(5);
    std::cout << "  reserve(5): size=" << a.size() << " cap=" << a.capacity() << '\n';
    std::cout << "  resize(5):  size=" << b.size() << " cap=" << b.capacity() << '\n';
    // PITFALL: `a[0] = 1;` after reserve is undefined behavior. There is no a[0].

    // emplace_back forwards its arguments to the constructor, so the element is
    // built in place. push_back({...}) builds a temporary and then moves it in.
    std::vector<std::pair<std::string, int>> people;
    people.emplace_back("ada", 36);
    people.push_back({"alan", 41});

    // PITFALL: iterator/reference invalidation.
    std::vector<int> nums{1, 2, 3};
    int& firstRef = nums[0];
    // nums.push_back(4);   // may reallocate, and then firstRef dangles
    (void)firstRef;
    // Safe options: keep indices instead of references, or reserve() up front.

    // Erasing while iterating: use the iterator that erase() returns.
    std::vector<int> w{1, 2, 3, 4, 5, 6};
    for (auto it = w.begin(); it != w.end();) {
        if (*it % 2 == 0) it = w.erase(it);  // erase returns the next valid iterator
        else ++it;
    }
    print("  odds kept", w);
    // That loop is O(n^2) in the worst case. The erase-remove idiom in A5 is O(n).
}

// -----------------------------------------------------------------------------
// A2. map vs unordered_map
// -----------------------------------------------------------------------------
void demo_maps() {
    section("A2. map vs unordered_map");

    // map: red-black tree, sorted by key, O(log n).
    // unordered_map: hash table, no order, O(1) average (O(n) worst case).
    std::map<std::string, int> ordered{{"pear", 3}, {"apple", 1}, {"fig", 2}};
    std::unordered_map<std::string, int> hashed(ordered.begin(), ordered.end());

    std::cout << "  map iterates sorted:";
    for (const auto& [key, value] : ordered)  // C++17 structured bindings
        std::cout << ' ' << key << '=' << value;
    std::cout << '\n';

    // PITFALL: operator[] INSERTS a default value if the key is missing.
    std::cout << "  size before ordered[\"banana\"]: " << ordered.size() << '\n';
    if (ordered["banana"] == 0) { /* just looking... */ }
    std::cout << "  size after:                      " << ordered.size() << '\n';
    // It also won't compile on a const map. Use find / count / at instead.

    // Looking up without inserting: C++17 if-with-initializer keeps `it` scoped.
    if (auto it = ordered.find("kiwi"); it != ordered.end())
        std::cout << "  found kiwi\n";
    else
        std::cout << "  no kiwi (and nothing got inserted)\n";

    // C++17 insertion helpers:
    auto [pos, inserted] = ordered.try_emplace("apple", 99);  // does NOT overwrite
    std::cout << "  try_emplace apple: inserted=" << std::boolalpha << inserted
              << " value=" << pos->second << '\n';
    ordered.insert_or_assign("apple", 99);  // DOES overwrite
    std::cout << "  insert_or_assign apple: " << ordered["apple"] << '\n';

    // Counting is the one place where operator[]'s auto-insert is exactly right.
    std::unordered_map<char, int> freq;
    for (char c : std::string("mississippi")) ++freq[c];
    std::cout << "  's' appears " << freq['s'] << " times\n";

    // PITFALL: std::pair has no std::hash, so this won't compile:
    //   std::unordered_map<std::pair<int,int>, int> bad;
    // You either supply a hash or use std::map (pair already has operator<).
    struct PairHash {
        std::size_t operator()(const std::pair<int, int>& p) const noexcept {
            std::uint64_t key = (std::uint64_t(std::uint32_t(p.first)) << 32) |
                                std::uint32_t(p.second);
            return std::hash<std::uint64_t>{}(key);
        }
    };
    std::unordered_map<std::pair<int, int>, char, PairHash> grid;
    grid[{0, 1}] = '#';
    std::cout << "  grid[{0,1}] = " << grid[{0, 1}] << '\n';
    (void)hashed;
}

// -----------------------------------------------------------------------------
// A3. set / multiset: sorted containers with O(log n) insert, erase and search
// -----------------------------------------------------------------------------
void demo_sets() {
    section("A3. set / multiset");

    std::set<int> s{5, 1, 4, 1, 3};  // duplicates dropped, kept sorted
    print("  set", s);
    std::cout << "  min=" << *s.begin() << " max=" << *s.rbegin() << '\n';

    // Use the MEMBER lower_bound, which is O(log n).
    auto it = s.lower_bound(2);  // first element >= 2
    std::cout << "  s.lower_bound(2) -> " << *it << '\n';
    // PITFALL: std::lower_bound(s.begin(), s.end(), 2) gives the right answer,
    // but set iterators aren't random-access, so it's O(n).

    std::multiset<int> ms{2, 2, 2, 7};
    ms.erase(ms.find(2));  // removes ONE copy of 2
    print("  multiset after erase(find(2))", ms);
    ms.erase(2);           // PITFALL: removes ALL copies of 2
    print("  multiset after erase(2)", ms);
}

// -----------------------------------------------------------------------------
// A4. Lambdas: captures, mutable, init-capture, generic, comparators
// -----------------------------------------------------------------------------
void demo_lambdas() {
    section("A4. lambdas");

    int threshold = 10;
    auto aboveByValue = [threshold](int x) { return x > threshold; };  // copied now
    auto aboveByRef   = [&threshold](int x) { return x > threshold; }; // live view
    threshold = 0;
    std::cout << std::boolalpha
              << "  by value: 5 > 10? " << aboveByValue(5) << '\n'
              << "  by ref:   5 > 0?  " << aboveByRef(5) << '\n';

    // Captured copies are const unless the lambda is `mutable`.
    int counter = 0;
    auto tick = [counter]() mutable { return ++counter; };
    tick(); tick();
    std::cout << "  tick() returned " << tick() << ", outer counter still " << counter << '\n';

    // Init-capture (C++14) lets you move things into the lambda.
    std::vector<std::string> words{"move", "me", "in"};
    auto owner = [w = std::move(words)]() { return w.size(); };
    std::cout << "  lambda owns " << owner() << " words; original now has "
              << words.size() << '\n';  // moved-from: valid but unspecified (empty in practice)

    // Generic lambda: `auto` parameters make it a template.
    auto add = [](auto a, auto b) { return a + b; };
    std::cout << "  add(1,2)=" << add(1, 2) << "  add(str,str)="
              << add(std::string("ab"), std::string("cd")) << '\n';

    // Comparator: sort by length, then alphabetically.
    std::vector<std::string> names{"bob", "alexandra", "al", "eve", "zed", "cy"};
    std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
        if (a.size() != b.size()) return a.size() < b.size();
        return a < b;
    });
    print("  by length then alpha", names);
    // PITFALL: a comparator must be a strict weak ordering. Use <, never <=.
    //          With <=, std::sort is undefined behavior and can read out of bounds.
    // PITFALL: returning a lambda that captures a local by reference gives you
    //          a dangling reference:
    //   auto makeAdder(int n) { return [&n](int x) { return x + n; }; }  // n dies here

    // stable_sort keeps equal elements in their original relative order.
    std::vector<std::pair<std::string, int>> scores{{"ann", 90}, {"bo", 85}, {"cat", 90}, {"di", 85}};
    std::stable_sort(scores.begin(), scores.end(),
                     [](const auto& a, const auto& b) { return a.second > b.second; });
    std::cout << "  stable by score:";
    for (const auto& [n, sc] : scores) std::cout << ' ' << n << '(' << sc << ')';
    std::cout << '\n';
}

// -----------------------------------------------------------------------------
// A5. <algorithm> and <numeric>: replace raw loops with named operations
// -----------------------------------------------------------------------------
void demo_algorithms() {
    section("A5. algorithms");

    // Erase-remove: remove_if shuffles the keepers to the front and returns
    // the new logical end. erase() then actually shrinks the vector.
    std::vector<int> v{5, -2, 9, -7, 3, 9, 0};
    v.erase(std::remove_if(v.begin(), v.end(), [](int x) { return x < 0; }), v.end());
    print("  negatives removed", v);
    // PITFALL: calling remove_if without erase leaves size() unchanged.

    // PITFALL: accumulate's result type is the type of the INITIAL VALUE.
    std::vector<double> halves{0.5, 0.5, 0.5};
    std::cout << "  accumulate(..., 0)   = " << std::accumulate(halves.begin(), halves.end(), 0) << '\n';
    std::cout << "  accumulate(..., 0.0) = " << std::accumulate(halves.begin(), halves.end(), 0.0) << '\n';
    // Same reason you write 0LL when summing ints that might overflow.

    // transform_reduce (C++17): map then reduce in one call.
    std::vector<int> xs{1, 2, 3, 4};
    long long sumSq = std::transform_reduce(xs.begin(), xs.end(), 0LL, std::plus<>{},
                                            [](int x) { return 1LL * x * x; });
    std::cout << "  sum of squares = " << sumSq << '\n';

    // Sort, unique, erase: deduplicate. unique only collapses ADJACENT equal
    // elements, so you have to sort first.
    std::vector<int> d{3, 1, 3, 2, 1, 2};
    std::sort(d.begin(), d.end());
    d.erase(std::unique(d.begin(), d.end()), d.end());
    print("  deduped", d);

    // min/max_element return ITERATORS. Use std::distance to get the index.
    std::vector<int> m{4, 9, 2, 9};
    auto maxIt = std::max_element(m.begin(), m.end());
    std::cout << "  max " << *maxIt << " at index " << std::distance(m.begin(), maxIt) << '\n';

    // nth_element: k-th smallest in O(n) average, without a full sort.
    std::vector<int> k{7, 2, 9, 4, 1, 8};
    std::nth_element(k.begin(), k.begin() + 2, k.end());
    std::cout << "  3rd smallest = " << k[2] << '\n';

    // A handful of small utilities.
    std::vector<int> idx(5);
    std::iota(idx.begin(), idx.end(), 0);  // 0 1 2 3 4
    print("  iota", idx);
    std::cout << "  count_if even = "
              << std::count_if(idx.begin(), idx.end(), [](int x) { return x % 2 == 0; }) << '\n';
    std::cout << "  any_of > 3 ? " << std::boolalpha
              << std::any_of(idx.begin(), idx.end(), [](int x) { return x > 3; }) << '\n';
    std::cout << "  clamp(15, 0, 10) = " << std::clamp(15, 0, 10)
              << ", gcd(12, 18) = " << std::gcd(12, 18) << '\n';
}

// =============================================================================
//  PART B: PRACTICE
// =============================================================================

// -----------------------------------------------------------------------------
// P0. Warm-ups: NO raw loops. Use <algorithm> / <numeric> only.
// -----------------------------------------------------------------------------

// (a) Remove all negative numbers from v, in place.
void removeNegatives(std::vector<int>& v) {
    // TODO
    (void)v;
}

// (b) Return the sum of squares. Values can be up to 1e5, so think about overflow.
long long sumOfSquares(const std::vector<int>& v) {
    // TODO
    (void)v;
    return 0;
}

// (c) Sort v ascending and remove duplicates, in place.
void sortUnique(std::vector<int>& v) {
    // TODO
    (void)v;
}

// (d) Return the index of the FIRST maximum element, or -1 if v is empty.
int indexOfMax(const std::vector<int>& v) {
    // TODO
    (void)v;
    return -1;
}

// (e) Count the words that start with an uppercase letter. Words may be empty.
//     Hint: std::isupper has a pitfall with plain char. What is it?
int countCapitalized(const std::vector<std::string>& words) {
    // TODO
    (void)words;
    return 0;
}

// -----------------------------------------------------------------------------
// P1. Group Anagrams (LeetCode 49)
// -----------------------------------------------------------------------------
// Group strings that are anagrams of each other. Any order of groups, and of
// words within a group, is fine.
//   in:  ["eat","tea","tan","ate","nat","bat"]
//   out: [["eat","tea","ate"], ["tan","nat"], ["bat"]]
//
// The C++ part: `strs` is taken BY VALUE, so you own the strings. Get them
// into the result without copying any of them. Where does std::move go?
std::vector<std::vector<std::string>> groupAnagrams(std::vector<std::string> strs) {
    // TODO
    (void)strs;
    return {};
}

// -----------------------------------------------------------------------------
// P2. Merge Intervals (LeetCode 56)
// -----------------------------------------------------------------------------
// Merge all overlapping intervals [start, end] and return them sorted.
//   in:  [(1,3),(2,6),(8,10),(15,18)]  ->  out: [(1,6),(8,10),(15,18)]
//   in:  [(1,4),(4,5)]                 ->  out: [(1,5)]   (touching counts)
//
// The C++ part: std::pair already has operator<. Do you even need a comparator?
// Use structured bindings and .back().
std::vector<std::pair<int, int>> mergeIntervals(std::vector<std::pair<int, int>> intervals) {
    // TODO
    (void)intervals;
    return {};
}

// -----------------------------------------------------------------------------
// P3. Top K Frequent Words (LeetCode 692)
// -----------------------------------------------------------------------------
// Return the k most frequent words, highest frequency first. Break ties
// alphabetically (lexicographically smaller word first).
//   words = ["i","love","leetcode","i","love","coding"], k = 2  ->  ["i","love"]
//
// The C++ part: write a comparator with a tie-break. Do you need a full sort,
// or does std::partial_sort do the job?
// BONUS: solve it in O(n log k) with a size-k std::priority_queue and a lambda
//        comparator (declared with decltype). Which way does the comparison flip?
std::vector<std::string> topKFrequent(const std::vector<std::string>& words, int k) {
    // TODO
    (void)words; (void)k;
    return {};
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

using Groups = std::vector<std::vector<std::string>>;
Groups normalize(Groups g) {
    for (auto& grp : g) std::sort(grp.begin(), grp.end());
    std::sort(g.begin(), g.end());
    return g;
}

void run_tests() {
    section("P0 warm-ups");
    {
        std::vector<int> v{3, -1, 4, -1, -5, 9};
        removeNegatives(v);
        CHECK((v == std::vector<int>{3, 4, 9}));
        std::vector<int> e;
        removeNegatives(e);
        CHECK(e.empty());

        CHECK(sumOfSquares({1, 2, 3}) == 14);
        CHECK(sumOfSquares({100000, 100000}) == 20000000000LL);
        CHECK(sumOfSquares({}) == 0);

        std::vector<int> s{5, 1, 5, 3, 1, 1};
        sortUnique(s);
        CHECK((s == std::vector<int>{1, 3, 5}));

        CHECK(indexOfMax({1, 7, 3, 7}) == 1);
        CHECK(indexOfMax({-5}) == 0);
        CHECK(indexOfMax({}) == -1);

        CHECK(countCapitalized({"Hello", "world", "", "C++", "x", "Zed"}) == 3);
    }

    section("P1 groupAnagrams");
    {
        Groups got = groupAnagrams({"eat", "tea", "tan", "ate", "nat", "bat"});
        Groups want = {{"eat", "tea", "ate"}, {"tan", "nat"}, {"bat"}};
        CHECK(normalize(got) == normalize(want));
        CHECK((normalize(groupAnagrams({""})) == Groups{{""}}));
        CHECK((normalize(groupAnagrams({"a"})) == Groups{{"a"}}));
        CHECK(groupAnagrams({}).empty());
    }

    section("P2 mergeIntervals");
    {
        using V = std::vector<std::pair<int, int>>;
        CHECK((mergeIntervals({{1, 3}, {2, 6}, {8, 10}, {15, 18}}) == V{{1, 6}, {8, 10}, {15, 18}}));
        CHECK((mergeIntervals({{1, 4}, {4, 5}}) == V{{1, 5}}));
        CHECK((mergeIntervals({{5, 7}, {1, 2}, {1, 10}}) == V{{1, 10}}));
        CHECK((mergeIntervals({{1, 1}}) == V{{1, 1}}));
        CHECK(mergeIntervals({}).empty());
    }

    section("P3 topKFrequent");
    {
        using S = std::vector<std::string>;
        CHECK((topKFrequent({"i", "love", "leetcode", "i", "love", "coding"}, 2) == S{"i", "love"}));
        CHECK((topKFrequent({"the", "day", "is", "sunny", "the", "the", "the",
                             "sunny", "is", "is"}, 4) == S{"the", "is", "sunny", "day"}));
        CHECK((topKFrequent({"b", "a", "c"}, 2) == S{"a", "b"}));
    }

    std::cout << "\n" << test::passed << " passed, " << test::failed << " failed\n";
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "demo" || mode == "all") {
        demo_vector();
        demo_maps();
        demo_sets();
        demo_lambdas();
        demo_algorithms();
    }
    if (mode == "test" || mode == "all") run_tests();
    return test::failed == 0 ? 0 : 1;
}
