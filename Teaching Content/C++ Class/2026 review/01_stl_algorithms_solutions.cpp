// =============================================================================
//  01_stl_algorithms_solutions.cpp: solutions to Part B
// =============================================================================
//  Build:  g++ -std=c++17 -Wall -Wextra -g 01_stl_algorithms_solutions.cpp -o s1sol
//  Run:    ./s1sol
// =============================================================================

#include <algorithm>
#include <cctype>
#include <functional>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

void section(const char* title) { std::cout << "\n=== " << title << " ===\n"; }

// -----------------------------------------------------------------------------
// P0. Warm-ups
// -----------------------------------------------------------------------------

void removeNegatives(std::vector<int>& v) {
    v.erase(std::remove_if(v.begin(), v.end(), [](int x) { return x < 0; }), v.end());
}

long long sumOfSquares(const std::vector<int>& v) {
    // Initial value 0LL makes the accumulator a long long. 1LL * x * x widens
    // BEFORE multiplying. (Writing (long long)(x * x) would overflow first.)
    return std::transform_reduce(v.begin(), v.end(), 0LL, std::plus<>{},
                                 [](int x) { return 1LL * x * x; });
    // C++11 alternative:
    // return std::accumulate(v.begin(), v.end(), 0LL,
    //                        [](long long acc, int x) { return acc + 1LL * x * x; });
}

void sortUnique(std::vector<int>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

int indexOfMax(const std::vector<int>& v) {
    if (v.empty()) return -1;
    // max_element returns the FIRST max (it uses <, not <=).
    return static_cast<int>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

int countCapitalized(const std::vector<std::string>& words) {
    // The pitfall: std::isupper(int) is undefined behavior for negative values
    // other than EOF, and plain char may be signed (e.g. UTF-8 bytes >= 0x80).
    // Cast to unsigned char first. Also, never read s[0] on an empty string.
    return static_cast<int>(std::count_if(words.begin(), words.end(), [](const std::string& s) {
        return !s.empty() && std::isupper(static_cast<unsigned char>(s[0]));
    }));
}

// -----------------------------------------------------------------------------
// P1. Group Anagrams
// -----------------------------------------------------------------------------
std::vector<std::vector<std::string>> groupAnagrams(std::vector<std::string> strs) {
    std::unordered_map<std::string, std::vector<std::string>> groups;
    for (auto& s : strs) {              // auto&, not auto: no copy here
        std::string key = s;            // the one copy we do need, for the key
        std::sort(key.begin(), key.end());
        groups[std::move(key)].push_back(std::move(s));  // move key and word in
    }

    std::vector<std::vector<std::string>> result;
    result.reserve(groups.size());
    for (auto& [key, words] : groups)   // auto& so we can move out of the map
        result.push_back(std::move(words));
    return result;                      // NRVO / implicit move, no copy
    // Alternative key for long strings: a 26-entry count array turned into a
    // string. That's O(L) instead of O(L log L).
}

// -----------------------------------------------------------------------------
// P2. Merge Intervals
// -----------------------------------------------------------------------------
std::vector<std::pair<int, int>> mergeIntervals(std::vector<std::pair<int, int>> intervals) {
    // No comparator needed: pair compares .first, then .second.
    std::sort(intervals.begin(), intervals.end());

    std::vector<std::pair<int, int>> merged;
    for (const auto& [start, end] : intervals) {
        if (!merged.empty() && start <= merged.back().second)
            merged.back().second = std::max(merged.back().second, end);
        else
            merged.emplace_back(start, end);
    }
    return merged;
}

// -----------------------------------------------------------------------------
// P3. Top K Frequent Words
// -----------------------------------------------------------------------------
std::vector<std::string> topKFrequent(const std::vector<std::string>& words, int k) {
    std::unordered_map<std::string, int> freq;
    for (const auto& w : words) ++freq[w];

    // "Comes first" ordering: higher count first, then alphabetical.
    auto before = [&freq](const std::string& a, const std::string& b) {
        int fa = freq.at(a), fb = freq.at(b);
        if (fa != fb) return fa > fb;
        return a < b;
    };

    std::vector<std::string> unique;
    unique.reserve(freq.size());
    for (const auto& [w, count] : freq) unique.push_back(w);

    // partial_sort only orders the first k elements: O(n log k).
    std::partial_sort(unique.begin(), unique.begin() + k, unique.end(), before);
    unique.resize(k);
    return unique;
}

// BONUS: a min-heap of size k.
// priority_queue keeps the element that is "largest" under its comparator on
// top. We want the WORST of our current k on top, so we can pop it. That means
// we pass `before` itself: under `before`, the element that comes last
// (the worst one) is the "largest".
std::vector<std::string> topKFrequentHeap(const std::vector<std::string>& words, int k) {
    std::unordered_map<std::string, int> freq;
    for (const auto& w : words) ++freq[w];

    auto before = [&freq](const std::string& a, const std::string& b) {
        int fa = freq.at(a), fb = freq.at(b);
        if (fa != fb) return fa > fb;
        return a < b;
    };
    std::priority_queue<std::string, std::vector<std::string>, decltype(before)> heap(before);

    for (const auto& [w, count] : freq) {
        heap.push(w);
        if (static_cast<int>(heap.size()) > k) heap.pop();  // drop the worst
    }

    std::vector<std::string> result;
    while (!heap.empty()) { result.push_back(heap.top()); heap.pop(); }
    std::reverse(result.begin(), result.end());  // worst came out first
    return result;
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

        // bonus version
        CHECK((topKFrequentHeap({"i", "love", "leetcode", "i", "love", "coding"}, 2) == S{"i", "love"}));
        CHECK((topKFrequentHeap({"the", "day", "is", "sunny", "the", "the", "the",
                                 "sunny", "is", "is"}, 4) == S{"the", "is", "sunny", "day"}));
        CHECK((topKFrequentHeap({"b", "a", "c"}, 2) == S{"a", "b"}));
    }

    std::cout << "\n" << test::passed << " passed, " << test::failed << " failed\n";
}

int main() {
    run_tests();
    return test::failed == 0 ? 0 : 1;
}
