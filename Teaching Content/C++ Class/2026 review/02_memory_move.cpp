// =============================================================================
//  02_memory_move.cpp: RAII, move semantics, rule of 0/3/5, smart pointers (C++17)
// =============================================================================
//
//  Build:  g++ -std=c++17 -Wall -Wextra -g 02_memory_move.cpp -o s2
//          (add -fsanitize=address,undefined to catch leaks and double frees)
//  Run:    ./s2 demo   -> Part A (live-coding demos)
//          ./s2 test   -> Part B (practice tests)
//          ./s2        -> both
//
//  Part A is a script for live coding. Tracer prints every constructor, copy,
//  move and destructor, so the audience can SEE what the language is doing.
//  Ask them to predict the output before you run each block.
//
//  Part B is practice. Solutions are in 02_memory_move_solutions.cpp.
// =============================================================================

#include <cstdio>
#include <iostream>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

void section(const char* title) { std::cout << "\n=== " << title << " ===\n"; }

// Prints every special member function call.
struct Tracer {
    std::string name;

    explicit Tracer(std::string n) : name(std::move(n)) { log("ctor"); }
    Tracer(const Tracer& o) : name(o.name + "'") { log("COPY ctor"); }  // copies get a ' mark
    Tracer(Tracer&& o) noexcept : name(std::move(o.name)) {
        o.name = "<moved-from>";
        log("move ctor");
    }
    Tracer& operator=(const Tracer& o) {
        name = o.name + "'";
        log("COPY assign");
        return *this;
    }
    Tracer& operator=(Tracer&& o) noexcept {
        name = std::move(o.name);
        o.name = "<moved-from>";
        log("move assign");
        return *this;
    }
    ~Tracer() { log("dtor"); }

    void log(const char* what) const { std::cout << "    [" << name << "] " << what << '\n'; }
};

// Counts copies and moves. The template flag controls whether the move
// constructor is noexcept (see A1).
template <bool NoexceptMove>
struct Counted {
    static inline int copies = 0;  // C++17 inline static member
    static inline int moves = 0;
    static void reset() { copies = moves = 0; }

    Counted() = default;
    Counted(const Counted&) { ++copies; }
    Counted(Counted&&) noexcept(NoexceptMove) { ++moves; }
    Counted& operator=(const Counted&) { ++copies; return *this; }
    Counted& operator=(Counted&&) noexcept(NoexceptMove) { ++moves; return *this; }
};

// =============================================================================
//  PART A: LIVE CODING
// =============================================================================

// -----------------------------------------------------------------------------
// A1. Move semantics
// -----------------------------------------------------------------------------
Tracer makePrvalue() { return Tracer("prvalue"); }  // C++17: guaranteed elision
Tracer makeNamed() {
    Tracer t("named");
    return t;  // NRVO if the compiler can do it, otherwise an implicit move
    // PITFALL: `return std::move(t);` BLOCKS NRVO. g++ warns: -Wpessimizing-move
}
void sink(Tracer t) { std::cout << "    sink got " << t.name << '\n'; }

void demo_move() {
    section("A1. move semantics");

    std::cout << "  -- copy vs move\n";
    Tracer a("a");
    Tracer b = a;             // lvalue: copy
    Tracer c = std::move(a);  // xvalue: move
    std::cout << "    a is now: " << a.name << '\n';
    // std::move moves NOTHING. It is only static_cast<T&&>. The move
    // constructor is what actually steals the resources.
    // A moved-from object is "valid but unspecified". You can assign to it or
    // destroy it. Don't read from it.

    std::cout << "  -- PITFALL: std::move on a const object copies\n";
    const Tracer k("k");
    Tracer d = std::move(k);  // const Tracer&& can't bind to Tracer&&, so the copy ctor wins

    std::cout << "  -- returning by value\n";
    Tracer p = makePrvalue();  // no copy and no move, just one ctor
    Tracer n = makeNamed();    // usually just one ctor too (NRVO)

    std::cout << "  -- sink parameter: pass by value, then the caller picks copy or move\n";
    sink(b);             // copy into the parameter
    sink(std::move(b));  // move into the parameter

    std::cout << "  -- vector growth only uses the move ctor if it is noexcept\n";
    Counted<true>::reset();
    Counted<false>::reset();
    std::vector<Counted<true>> fast;
    std::vector<Counted<false>> slow;
    for (int i = 0; i < 100; ++i) { fast.emplace_back(); slow.emplace_back(); }
    std::cout << "    noexcept move:     copies=" << Counted<true>::copies
              << " moves=" << Counted<true>::moves << '\n';
    std::cout << "    NOT noexcept move: copies=" << Counted<false>::copies
              << " moves=" << Counted<false>::moves << '\n';
    // Why: vector promises the strong exception guarantee. If a move threw
    // halfway through reallocating, the original elements would be lost.
    // That's why vector uses std::move_if_noexcept.
    // Rule: mark your move constructor and move assignment noexcept.

    std::cout << "  -- end of scope: destructors run in REVERSE order of construction\n";
}

// -----------------------------------------------------------------------------
// A2. RAII: the destructor is the cleanup code
// -----------------------------------------------------------------------------
struct Guard {
    const char* what;
    explicit Guard(const char* w) : what(w) { std::cout << "    acquire " << what << '\n'; }
    ~Guard() { std::cout << "    release " << what << '\n'; }
    Guard(const Guard&) = delete;             // a resource shouldn't be copied
    Guard& operator=(const Guard&) = delete;
};

void doWork(bool fail) {
    Guard lock("mutex");
    Guard file("file");
    if (fail) throw std::runtime_error("boom");
    std::cout << "    working...\n";
}

void demo_raii() {
    section("A2. RAII");
    doWork(false);
    try {
        doWork(true);
    } catch (const std::exception& e) {
        std::cout << "    caught: " << e.what() << '\n';
    }
    // Even with an exception, both resources were released in reverse order.
    // No try/finally needed. This is how std::lock_guard, std::fstream,
    // std::vector and std::unique_ptr all work.
    // PITFALL: never throw from a destructor. Destructors are implicitly
    // noexcept, so a throw there calls std::terminate.
}

// -----------------------------------------------------------------------------
// A3. Rule of 0 / 3 / 5
// -----------------------------------------------------------------------------
//  Rule of 3: if you write a destructor, copy ctor OR copy assignment, you
//             almost certainly need all three. (The class owns a raw resource.)
//  Rule of 5: add move ctor and move assignment to that list.
//  Rule of 0: the best option. Don't write any of them. Use members that
//             manage themselves (string, vector, unique_ptr...).

struct Student {  // rule of zero: the compiler generates everything correctly
    std::string name;
    std::vector<int> grades;
    std::unique_ptr<int> lockerCode;  // unique_ptr makes Student move-only
};
static_assert(!std::is_copy_constructible_v<Student>);
static_assert(std::is_nothrow_move_constructible_v<Student>);

struct Sneaky {
    Counted<true> member;
    ~Sneaky() {}  // a user-declared dtor (even `= default`) SUPPRESSES the implicit moves
};

void demo_rule_of_five() {
    section("A3. rule of 0/3/5");

    Student s{"ada", {90, 95}, std::make_unique<int>(1234)};
    Student t = std::move(s);  // fine: memberwise move
    // Student u = t;          // won't compile, and that's what we want
    std::cout << "    moved student: " << t.name << ", locker " << *t.lockerCode << '\n';

    Counted<true>::reset();
    Sneaky x;
    Sneaky y = std::move(x);  // looks like a move...
    (void)y;
    std::cout << "    PITFALL: Sneaky 'move' did copies=" << Counted<true>::copies
              << " moves=" << Counted<true>::moves << '\n';
    // With no move ctor declared, the rvalue binds to the copy ctor. Nothing
    // warns you. You just get a silent slowdown.
    //
    // The classic rule-of-3 bug, shown in a comment because it crashes:
    //   struct Bad { int* p = new int[10]; ~Bad() { delete[] p; } };
    //   Bad a; Bad b = a;   // shallow copy: both own p, so it gets deleted twice
    // You'll fix this properly in P1.
}

// -----------------------------------------------------------------------------
// A4. unique_ptr: single ownership, zero overhead
// -----------------------------------------------------------------------------
struct Shape {
    virtual ~Shape() = default;  // PITFALL: without this, deleting a derived
                                 // object through Shape* is undefined behavior
    virtual double area() const = 0;
};
struct Square : Shape {
    double side;
    explicit Square(double s) : side(s) {}
    double area() const override { return side * side; }
};
struct Rect : Shape {
    double w, h;
    Rect(double w_, double h_) : w(w_), h(h_) {}
    double area() const override { return w * h; }
};

void demo_unique_ptr() {
    section("A4. unique_ptr");

    auto p = std::make_unique<Tracer>("owned");  // prefer make_unique over `new`
    // auto q = p;                               // won't compile: not copyable
    auto q = std::move(p);                       // ownership transferred
    std::cout << "    p is " << (p ? "owning" : "null") << ", q owns " << q->name << '\n';

    Tracer* observer = q.get();  // non-owning raw pointer: fine for "just looking"
    std::cout << "    observer sees " << observer->name << '\n';
    q.reset();                   // destroys the Tracer now; observer is dangling
    std::cout << "    after reset\n";

    // A custom deleter turns any C handle into an RAII type.
    auto closer = [](std::FILE* f) {
        if (f) { std::fclose(f); std::cout << "    FILE closed by deleter\n"; }
    };
    {
        std::unique_ptr<std::FILE, decltype(closer)> file(std::tmpfile(), closer);
        if (file) std::fputs("hello", file.get());
    }

    // Polymorphic containers: vector<unique_ptr<Base>>
    std::vector<std::unique_ptr<Shape>> shapes;
    shapes.push_back(std::make_unique<Square>(2.0));
    shapes.push_back(std::make_unique<Rect>(2.0, 3.0));
    double total = 0;
    for (const auto& sp : shapes) total += sp->area();
    std::cout << "    total area = " << total << '\n';

    // Parameter conventions (worth putting on a slide):
    //   void look(const Widget&);              just looking (the default choice)
    //   void look(const Widget*);              just looking, may be null
    //   void take(std::unique_ptr<Widget>);    takes ownership (sink)
    //   void reseat(std::unique_ptr<Widget>&); may replace the caller's pointer
    //   Passing `const std::unique_ptr<Widget>&` is almost never what you want.
    //
    // LeetCode's ListNode* / TreeNode* are raw owning pointers that nobody
    // frees. That's fine for a judge, but in an interview, mention who owns
    // the nodes.
}

// -----------------------------------------------------------------------------
// A5. shared_ptr and weak_ptr
// -----------------------------------------------------------------------------
struct Person {
    std::string name;
    std::shared_ptr<Person> partner;  // strong reference
    explicit Person(std::string n) : name(std::move(n)) {}
    ~Person() { std::cout << "    ~Person " << name << '\n'; }
};
struct SafePerson {
    std::string name;
    std::weak_ptr<SafePerson> partner;  // weak reference: doesn't keep it alive
    explicit SafePerson(std::string n) : name(std::move(n)) {}
    ~SafePerson() { std::cout << "    ~SafePerson " << name << '\n'; }
};

void demo_shared_ptr() {
    section("A5. shared_ptr / weak_ptr");

    auto s1 = std::make_shared<Tracer>("shared");  // one allocation: object + control block
    std::cout << "    use_count = " << s1.use_count() << '\n';
    {
        auto s2 = s1;
        std::cout << "    use_count = " << s1.use_count() << " (copy in inner scope)\n";
    }
    std::cout << "    use_count = " << s1.use_count() << '\n';
    // The reference count is atomic, so copying a shared_ptr is NOT free.
    // Pass `const T&` when you're not sharing ownership.

    std::cout << "  -- PITFALL: a cycle of shared_ptrs never gets freed\n";
    std::weak_ptr<Person> probe;
    {
        auto alice = std::make_shared<Person>("alice");
        auto bob = std::make_shared<Person>("bob");
        alice->partner = bob;
        bob->partner = alice;
        probe = alice;
    }  // no destructor messages print here!
    std::cout << "    after scope, alice expired? " << std::boolalpha << probe.expired()
              << "  <- leaked\n";
    if (auto a = probe.lock()) a->partner.reset();  // break the cycle by hand so the demo stays leak-free

    std::cout << "  -- fix: one side holds a weak_ptr\n";
    {
        auto alice = std::make_shared<SafePerson>("alice");
        auto bob = std::make_shared<SafePerson>("bob");
        alice->partner = bob;
        bob->partner = alice;
        if (auto partner = alice->partner.lock())  // lock() -> shared_ptr, or null if it's gone
            std::cout << "    alice's partner is " << partner->name << '\n';
    }  // both destructors run
}

// =============================================================================
//  PART B: PRACTICE
// =============================================================================

// Allocation tracker used by P1's tests. Allocate ONLY through these.
namespace alloc {
inline int live = 0;  // number of outstanding allocations
inline int* allocate(std::size_t n) { ++live; return new int[n]; }
inline void deallocate(int* p) {
    if (p) { --live; delete[] p; }
}
}  // namespace alloc

// -----------------------------------------------------------------------------
// P1. Implement the Rule of Five
// -----------------------------------------------------------------------------
// Buffer owns a heap array of ints. Implement the five special members and
// swap. Requirements:
//   * Copies are DEEP (independent memory).
//   * Moves steal the pointer. No allocation, and the source is left
//     empty: size()==0, data()==nullptr.
//   * Self-assignment works. No leaks (the tests check alloc::live).
//   * Moves are noexcept.
//   * An empty Buffer holds nullptr and doesn't allocate.
// Hint: look up the copy-and-swap idiom. It's one way to write copy
// assignment that is exception-safe and handles self-assignment for free.
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t n, int fill = 0)
        : data_(n ? alloc::allocate(n) : nullptr), size_(n) {
        for (std::size_t i = 0; i < n; ++i) data_[i] = fill;
    }

    // ---- TODO: the five --------------------------------------------------
    Buffer(const Buffer& other) {
        // TODO: deep copy
        (void)other;
    }
    Buffer& operator=(const Buffer& other) {
        // TODO
        (void)other;
        return *this;
    }
    Buffer(Buffer&& other) noexcept {
        // TODO: steal, then leave `other` empty
        (void)other;
    }
    Buffer& operator=(Buffer&& other) noexcept {
        // TODO: don't leak what *this already owns
        (void)other;
        return *this;
    }
    ~Buffer() {
        // TODO
    }
    friend void swap(Buffer& a, Buffer& b) noexcept {
        // TODO
        (void)a; (void)b;
    }
    // ----------------------------------------------------------------------

    std::size_t size() const { return size_; }
    const int* data() const { return data_; }
    int& operator[](std::size_t i) { return data_[i]; }
    const int& operator[](std::size_t i) const { return data_[i]; }

private:
    int* data_ = nullptr;
    std::size_t size_ = 0;
};

// -----------------------------------------------------------------------------
// P2. LRU Cache (LeetCode 146)
// -----------------------------------------------------------------------------
// get(key): return the value, or -1 if absent. Counts as a "use".
// put(key, value): insert or update (also a "use"). If that pushes the size
//                  past capacity, evict the least recently used key.
// Both must be O(1). capacity >= 1.
//
// The C++ part: std::list<std::pair<int,int>> plus
// std::unordered_map<int, std::list<...>::iterator>.
//   * Why are list iterators safe to store, when vector iterators aren't?
//   * Look up std::list::splice. It moves a node with no allocation and
//     without invalidating iterators.
class LRUCache {
public:
    explicit LRUCache(std::size_t capacity) : capacity_(capacity) {}

    int get(int key) {
        // TODO
        (void)key;
        return -1;
    }

    void put(int key, int value) {
        // TODO
        (void)key; (void)value; (void)capacity_;
    }

private:
    std::size_t capacity_;
    // TODO: add your members
};

// -----------------------------------------------------------------------------
// P3. Linked lists that own their nodes
// -----------------------------------------------------------------------------
// The same node as LeetCode's, but `next` is a unique_ptr, so the list frees
// itself. Every pointer change now has to be a move. The compiler will reject
// anything that would duplicate ownership.
struct Node {
    int val;
    std::unique_ptr<Node> next;
    explicit Node(int v, std::unique_ptr<Node> n = nullptr) : val(v), next(std::move(n)) {}
};

// (a) Reverse the list (LeetCode 206). Iterative, O(1) extra space.
std::unique_ptr<Node> reverseList(std::unique_ptr<Node> head) {
    // TODO
    return head;
}

// (b) Merge two sorted lists into one sorted list (LeetCode 21). Reuse the nodes.
//     Hint: track a `std::unique_ptr<Node>* tail`, a pointer to the slot that
//     should receive the next node.
std::unique_ptr<Node> mergeTwoLists(std::unique_ptr<Node> a, std::unique_ptr<Node> b) {
    // TODO
    (void)b;
    return a;
}

// (c) BONUS: destroying a long unique_ptr list is RECURSIVE (~Node destroys
//     next, which destroys its next, and so on), so a 1,000,000-node list can
//     overflow the stack. Write an iterative clear that leaves head == nullptr.
void clearList(std::unique_ptr<Node>& head) {
    // TODO
    (void)head;
}

// Helpers (provided)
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

            Buffer b = a;  // copy ctor
            CHECK(holds(b, 3, 7));
            CHECK(b.data() != a.data());  // deep
            if (b.size() == 3) b[0] = 99;
            CHECK(a[0] == 7);             // independent

            Buffer c(10, 1);
            c = a;  // copy assign (different size)
            CHECK(holds(c, 3, 7));
            CHECK(c.data() != a.data());

            Buffer& alias = c;
            c = alias;  // self-assignment
            CHECK(holds(c, 3, 7));

            const int* stolen = a.data();
            Buffer d = std::move(a);  // move ctor
            CHECK(d.data() == stolen);  // no new allocation
            CHECK(holds(d, 3, 7));
            CHECK(a.size() == 0 && a.data() == nullptr);

            Buffer e(5, 2);
            const int* stolen2 = d.data();
            e = std::move(d);  // move assign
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
        CHECK(alloc::live == 0);  // no leaks
        if (alloc::live != 0) std::cout << "  (leaked " << alloc::live << " allocations)\n";
    }

    section("P2 LRUCache");
    {
        LRUCache c(2);
        c.put(1, 1);
        c.put(2, 2);
        CHECK(c.get(1) == 1);   // 1 is now most recent
        c.put(3, 3);            // evicts 2
        CHECK(c.get(2) == -1);
        c.put(4, 4);            // evicts 1
        CHECK(c.get(1) == -1);
        CHECK(c.get(3) == 3);
        CHECK(c.get(4) == 4);

        LRUCache u(2);
        u.put(1, 1);
        u.put(2, 2);
        u.put(1, 10);           // update counts as a use, so 2 is now LRU
        u.put(3, 3);            // evicts 2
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
    }

    std::cout << "\n" << test::passed << " passed, " << test::failed << " failed\n";
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "demo" || mode == "all") {
        demo_move();
        demo_raii();
        demo_rule_of_five();
        demo_unique_ptr();
        demo_shared_ptr();
    }
    if (mode == "test" || mode == "all") run_tests();
    return test::failed == 0 ? 0 : 1;
}
