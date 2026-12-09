// =============================================================================
//  02_memory_move_solutions.cpp: solutions to Part B
// =============================================================================
//  Build:  g++ -std=c++17 -Wall -Wextra -g -fsanitize=address,undefined
//              02_memory_move_solutions.cpp -o s2sol
//  Run:    ./s2sol
// =============================================================================

#include <algorithm>
#include <iostream>
#include <list>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

void section(const char* title) { std::cout << "\n=== " << title << " ===\n"; }

namespace alloc {
inline int live = 0;
inline int* allocate(std::size_t n) { ++live; return new int[n]; }
inline void deallocate(int* p) {
    if (p) { --live; delete[] p; }
}
}  // namespace alloc

// -----------------------------------------------------------------------------
// P1. Rule of Five
// -----------------------------------------------------------------------------
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t n, int fill = 0)
        : data_(n ? alloc::allocate(n) : nullptr), size_(n) {
        for (std::size_t i = 0; i < n; ++i) data_[i] = fill;
    }

    // Copy ctor: allocate our own memory, then copy the elements.
    Buffer(const Buffer& other)
        : data_(other.size_ ? alloc::allocate(other.size_) : nullptr), size_(other.size_) {
        std::copy(other.data_, other.data_ + size_, data_);
    }

    // Copy assignment via copy-and-swap:
    //  1. Copy into a temporary. If that throws, *this is untouched (strong guarantee).
    //  2. Swap guts with the temporary. That's noexcept.
    //  3. The temporary's destructor frees our OLD memory.
    // Self-assignment works with no special case. (It costs one extra copy,
    // which is fine.)
    Buffer& operator=(const Buffer& other) {
        Buffer tmp(other);
        swap(*this, tmp);
        return *this;
    }

    // Move ctor: steal the pointer. std::exchange(x, v) sets x = v and
    // returns the old x, so you steal and reset in one step.
    Buffer(Buffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

    // Move assignment: free what we own, then steal.
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            alloc::deallocate(data_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    ~Buffer() { alloc::deallocate(data_); }

    // A hidden friend, found by ADL. `using std::swap` is the idiom for
    // "call the best swap available".
    friend void swap(Buffer& a, Buffer& b) noexcept {
        using std::swap;
        swap(a.data_, b.data_);
        swap(a.size_, b.size_);
    }

    std::size_t size() const { return size_; }
    const int* data() const { return data_; }
    int& operator[](std::size_t i) { return data_[i]; }
    const int& operator[](std::size_t i) const { return data_[i]; }

private:
    int* data_ = nullptr;
    std::size_t size_ = 0;
};
// Talking point: in real code you'd write `std::vector<int> data_;` and
// follow the rule of zero. This exercise is how vector works underneath.

// -----------------------------------------------------------------------------
// P2. LRU Cache
// -----------------------------------------------------------------------------
// Why std::list: its iterators stay valid when OTHER elements are inserted
// or erased, and splice() relinks a node without invalidating anything. A
// vector's iterators would be invalidated by every erase or reallocation.
class LRUCache {
public:
    explicit LRUCache(std::size_t capacity) : capacity_(capacity) {}

    int get(int key) {
        auto it = index_.find(key);
        if (it == index_.end()) return -1;
        touch(it->second);
        return it->second->second;
    }

    void put(int key, int value) {
        if (auto it = index_.find(key); it != index_.end()) {
            it->second->second = value;
            touch(it->second);
            return;
        }
        items_.emplace_front(key, value);
        index_[key] = items_.begin();
        if (items_.size() > capacity_) {
            index_.erase(items_.back().first);  // erase from the map BEFORE popping
            items_.pop_back();
        }
    }

private:
    using List = std::list<std::pair<int, int>>;  // (key, value); front = most recent

    // Move a node to the front in O(1). No allocation, iterator stays valid.
    void touch(List::iterator it) { items_.splice(items_.begin(), items_, it); }

    std::size_t capacity_;
    List items_;
    std::unordered_map<int, List::iterator> index_;
};

// -----------------------------------------------------------------------------
// P3. Linked lists that own their nodes
// -----------------------------------------------------------------------------
struct Node {
    int val;
    std::unique_ptr<Node> next;
    explicit Node(int v, std::unique_ptr<Node> n = nullptr) : val(v), next(std::move(n)) {}
};

// (a) The same three-pointer dance as the raw version, except every `=`
//     becomes a move, because ownership is always in exactly one place.
std::unique_ptr<Node> reverseList(std::unique_ptr<Node> head) {
    std::unique_ptr<Node> prev;
    while (head) {
        auto rest = std::move(head->next);  // detach the tail
        head->next = std::move(prev);       // point back
        prev = std::move(head);             // advance prev
        head = std::move(rest);             // advance head
    }
    return prev;
}

// (b) `tail` points at the unique_ptr SLOT where the next node should go:
//     first &head, then &lastNode->next. That way the first node needs no
//     dummy and no special case.
std::unique_ptr<Node> mergeTwoLists(std::unique_ptr<Node> a, std::unique_ptr<Node> b) {
    std::unique_ptr<Node> head;
    std::unique_ptr<Node>* tail = &head;
    while (a && b) {
        auto& src = (a->val <= b->val) ? a : b;  // a reference to whichever list wins
        *tail = std::move(src);                  // take its front node
        src = std::move((*tail)->next);          // that list continues from the next node
        tail = &(*tail)->next;                   // the next slot to fill
    }
    *tail = a ? std::move(a) : std::move(b);     // append whatever is left
    return head;
}

// (c) unique_ptr move assignment does `reset(other.release())`. release()
//     detaches next BEFORE the old head is deleted, so each node is destroyed
//     with next == nullptr. No recursion.
void clearList(std::unique_ptr<Node>& head) {
    while (head) head = std::move(head->next);
}
// In a real List class, put this loop in ~List() so users get it for free.

std::unique_ptr<Node> fromVector(const std::vector<int>& v) {
    std::unique_ptr<Node> head;
    for (auto it = v.rbegin(); it != v.rend(); ++it)
        head = std::make_unique<Node>(*it, std::move(head));
    return head;
}
std::vector<int> toVector(const Node* n) {
    std::vector<int> out;
    for (; n; n = n->next.get()) out.push_back(n->val);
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

bool holds(const Buffer& b, std::size_t n, int v) {
    if (b.size() != n || (n > 0 && b.data() == nullptr)) return false;
    for (std::size_t i = 0; i < n; ++i)
        if (b[i] != v) return false;
    return true;
}

void run_tests() {
    section("P1 Buffer (rule of five)");
    {
        alloc::live = 0;
        {
            Buffer a(3, 7);
            CHECK(holds(a, 3, 7));

            Buffer b = a;
            CHECK(holds(b, 3, 7));
            CHECK(b.data() != a.data());
            if (b.size() == 3) b[0] = 99;
            CHECK(a[0] == 7);

            Buffer c(10, 1);
            c = a;
            CHECK(holds(c, 3, 7));
            CHECK(c.data() != a.data());

            Buffer& alias = c;
            c = alias;
            CHECK(holds(c, 3, 7));

            const int* stolen = a.data();
            Buffer d = std::move(a);
            CHECK(d.data() == stolen);
            CHECK(holds(d, 3, 7));
            CHECK(a.size() == 0 && a.data() == nullptr);

            Buffer e(5, 2);
            const int* stolen2 = d.data();
            e = std::move(d);
            CHECK(e.data() == stolen2);
            CHECK(holds(e, 3, 7));
            CHECK(d.size() == 0 && d.data() == nullptr);

            Buffer f(2, 4), g(4, 8);
            swap(f, g);
            CHECK(holds(f, 4, 8) && holds(g, 2, 4));

            Buffer empty;
            Buffer emptyCopy = empty;
            CHECK(emptyCopy.size() == 0 && emptyCopy.data() == nullptr);

            std::vector<Buffer> vec;
            for (int i = 0; i < 20; ++i) vec.emplace_back(4, i);
            CHECK(holds(vec[0], 4, 0) && holds(vec[19], 4, 19));
        }
        CHECK(std::is_nothrow_move_constructible_v<Buffer>);
        CHECK(std::is_nothrow_move_assignable_v<Buffer>);
        CHECK(alloc::live == 0);
        if (alloc::live != 0) std::cout << "  (leaked " << alloc::live << " allocations)\n";
    }

    section("P2 LRUCache");
    {
        LRUCache c(2);
        c.put(1, 1);
        c.put(2, 2);
        CHECK(c.get(1) == 1);
        c.put(3, 3);
        CHECK(c.get(2) == -1);
        c.put(4, 4);
        CHECK(c.get(1) == -1);
        CHECK(c.get(3) == 3);
        CHECK(c.get(4) == 4);

        LRUCache u(2);
        u.put(1, 1);
        u.put(2, 2);
        u.put(1, 10);
        u.put(3, 3);
        CHECK(u.get(1) == 10);
        CHECK(u.get(2) == -1);
        CHECK(u.get(3) == 3);

        LRUCache one(1);
        one.put(5, 5);
        one.put(6, 6);
        CHECK(one.get(5) == -1);
        CHECK(one.get(6) == 6);
    }

    section("P3 unique_ptr lists");
    {
        using V = std::vector<int>;
        CHECK((toVector(reverseList(fromVector({1, 2, 3, 4, 5})).get()) == V{5, 4, 3, 2, 1}));
        CHECK((toVector(reverseList(fromVector({1})).get()) == V{1}));
        CHECK(reverseList(nullptr) == nullptr);

        CHECK((toVector(mergeTwoLists(fromVector({1, 2, 4}), fromVector({1, 3, 4})).get()) ==
               V{1, 1, 2, 3, 4, 4}));
        CHECK((toVector(mergeTwoLists(nullptr, fromVector({0})).get()) == V{0}));
        CHECK((toVector(mergeTwoLists(fromVector({5, 6}), nullptr).get()) == V{5, 6}));
        CHECK(mergeTwoLists(nullptr, nullptr) == nullptr);

        auto list = fromVector({1, 2, 3});
        clearList(list);
        CHECK(list == nullptr);

        // Without clearList, letting this go out of scope would likely overflow the stack.
        auto big = fromVector(std::vector<int>(1'000'000, 1));
        clearList(big);
        CHECK(big == nullptr);
    }

    std::cout << "\n" << test::passed << " passed, " << test::failed << " failed\n";
}

int main() {
    run_tests();
    return test::failed == 0 ? 0 : 1;
}
