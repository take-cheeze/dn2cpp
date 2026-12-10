// nfcast JIT profile: the sampling profiler of the loops' machine code (nfcast_jitprof.hpp; docs/notes/ast.md, "JIT profile").
//
// The sampling. A POSIX timer on the CPU-time clock of a thread (timer_create(CLOCK_THREAD_CPUTIME_ID) with SIGEV_THREAD_ID) sends
// that thread SIGPROF every 1/hz seconds of the CPU time it uses: a thread that waits is not sampled, and a busy one is sampled at the
// rate whatever else the machine runs. Each thread that compiles a loop while the profiler runs gets its own timer (the loops run on
// the thread that compiles them: the JIT compiles at the takeover, on the interpreter's thread). When timer_create fails, setitimer
// (ITIMER_PROF, the CPU time of the whole process, delivered to any of its threads) is the fallback.
//
// The handler. It is async-signal-safe: it reads the instruction pointer the signal interrupted (uc_mcontext.gregs[REG_RIP]), looks
// it up in a fixed table of the code regions that are live (an array of atomic pointers, read without a lock), and adds one to the
// counter of that byte of the region (relaxed atomics: a sample is a count, nothing orders on it). It allocates nothing, takes no
// lock, does not unwind and makes no system call. A sample outside every region counts as outside: the interpreter, the C tier, the
// helpers the code calls (jit_call_helper, jit_pow ...; the stack is not walked, so the time of a helper is not the loop's), and the
// rest. A SIGPROF that is not the profiler's (another timer's, or a kill) goes to the handler that was installed before, if any.
// The instruction pointer of an interrupted thread is always at the start of an instruction: the one that was about to run, so a
// sample counts against the instruction after the one that took the time (the skid of every timer-based profiler), and the counters
// that are not at an instruction start stay zero.
//
// The regions. prof_register (called by jit::compile once the code is mapped read and execute) makes a record of the code: its range,
// a counter per byte, a copy of the bytes and of the encoder's tables (Code::insn_starts, pc_lines) and the loop's name; it puts the
// record in a free slot of the table. prof_unregister (Code::~Code, before munmap) clears the slot and keeps the record: the report
// at exit shows the loops of a State that is gone, with the bytes copied while the code was mapped. The records are freed only by
// reset(), which waits until no handler is running. The writers take a mutex; the handler never does (a handler that interrupts a
// writer on its own thread cannot deadlock). A slot is cleared before the code is unmapped, and the record outlives it, so the handler
// never reads freed memory; a region whose slot was cleared stops counting, which is right, since its code is gone.
//
// The cost when it is off: prof_register reads NFCAST_JIT_PROFILE once and returns; Code::~Code tests one pointer. Nothing is installed.
#include "nfcast_jitprof.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "nfcast_jit.hpp"

#if defined(__x86_64__) && defined(__linux__)
#include <sched.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#define NFCAST_JIT_X64 1
#else
#define NFCAST_JIT_X64 0
#endif

namespace nfcast {
namespace jit {

#if NFCAST_JIT_X64

namespace {

// One compiled loop's code, as the profiler keeps it (see "The regions" above).
struct Region {
  std::uintptr_t begin = 0;  // the first byte of the code
  std::size_t len = 0;       // the bytes of code (Code::code_bytes: the page's tail after it is not the loop's)
  std::unique_ptr<std::atomic<std::uint32_t>[]> counts;  // a counter per byte of the code
  std::atomic<std::uint64_t> samples{0};
  int slot = -1;     // its slot in the table while it is registered, -1 once it is not
  unsigned seq = 0;  // the order it was registered in
  std::string name;
  std::string symbol;  // Code::symbol
  std::vector<std::uint8_t> bytes;  // a copy of the code
  std::vector<std::uint32_t> starts;
  std::vector<Code::PcLine> lines;
};

// The state the handler reads: plain globals with constant initialization (no guard, nothing to construct or destroy at exit).
constexpr int kSlots = 512;
std::atomic<Region*> g_slots[kSlots] = {};
std::atomic<int> g_hw{0};  // the slots in use are below this
std::atomic<std::uint64_t> g_total{0}, g_outside{0};
std::atomic<int> g_inflight{0};  // handlers running now (reset() waits for none)
std::atomic<bool> g_active{false};
enum { M_NONE = 0, M_TIMER = 1, M_ITIMER = 2 };
std::atomic<int> g_mode{M_NONE};
struct sigaction g_old;  // the handler before ours, written before ours is installed
char g_cookie;           // the sigev_value of our timers: a SI_TIMER signal with another value is not ours

// The writers' side: behind a mutex, allocated once and never destroyed (the report runs at exit, after main).
struct Book {
  std::mutex mu;
  std::vector<std::unique_ptr<Region>> regions;  // live and freed, in the order they were registered
  struct Timer {
    pid_t tid;
    timer_t id;
  };
  std::vector<Timer> timers;
  bool installed = false;  // our handler is installed
  int hz = prof::kDefaultHz;
  unsigned seq = 0;
  std::uint64_t dropped = 0;  // loops compiled while every slot was taken: not profiled
  double cpu0 = -1;           // the CPU time of the process when the sampling started (for the rate the report shows)
  double cpu_spent = 0;       // the CPU time of the process sampled by the runs that ended (stop)
};

double cpu_now() {
  struct timespec ts;
  if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0;
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}
Book& book() {
  static Book* b = new Book;
  return *b;
}

void on_sigprof(int sig, siginfo_t* si, void* ucv) {
  int saved_errno = errno;
  bool ours;
  if (si && si->si_code == SI_TIMER) ours = si->si_value.sival_ptr == &g_cookie;
  else ours = g_mode.load(std::memory_order_relaxed) == M_ITIMER && si && si->si_code == SI_KERNEL;
  if (!ours) {  // another's SIGPROF: to the handler before ours (the default action, ending the process, is not taken)
    if (g_old.sa_flags & SA_SIGINFO) {
      if (g_old.sa_sigaction) g_old.sa_sigaction(sig, si, ucv);
    } else if (g_old.sa_handler != SIG_DFL && g_old.sa_handler != SIG_IGN) {
      g_old.sa_handler(sig);
    }
    errno = saved_errno;
    return;
  }
  g_inflight.fetch_add(1, std::memory_order_acquire);
  if (g_active.load(std::memory_order_relaxed) && ucv) {
    const ucontext_t* uc = static_cast<const ucontext_t*>(ucv);
#ifdef REG_RIP
    std::uintptr_t rip = static_cast<std::uintptr_t>(uc->uc_mcontext.gregs[REG_RIP]);
#else
    std::uintptr_t rip = static_cast<std::uintptr_t>(uc->uc_mcontext.gregs[16]);  // REG_RIP of <sys/ucontext.h>
#endif
    g_total.fetch_add(1, std::memory_order_relaxed);
    bool hit = false;
    int hw = g_hw.load(std::memory_order_acquire);
    for (int k = 0; k < hw; ++k) {
      Region* r = g_slots[k].load(std::memory_order_acquire);
      if (r && rip - r->begin < r->len) {
        r->counts[rip - r->begin].fetch_add(1, std::memory_order_relaxed);
        r->samples.fetch_add(1, std::memory_order_relaxed);
        hit = true;
        break;
      }
    }
    if (!hit) g_outside.fetch_add(1, std::memory_order_relaxed);
  }
  g_inflight.fetch_sub(1, std::memory_order_release);
  errno = saved_errno;
}

// Arms a timer for the calling thread unless it has one (or the process-wide fallback runs). Called with the mutex held.
bool arm_thread_locked(Book& bk) {
  if (g_mode.load() == M_ITIMER) return true;
  pid_t tid = static_cast<pid_t>(syscall(SYS_gettid));
  for (const Book::Timer& t : bk.timers)
    if (t.tid == tid) return true;
  long period_ns = 1000000000L / bk.hz;
  struct sigevent sev;
  std::memset(&sev, 0, sizeof sev);
  sev.sigev_notify = SIGEV_THREAD_ID;
  sev.sigev_signo = SIGPROF;
  sev.sigev_value.sival_ptr = &g_cookie;
#ifdef sigev_notify_thread_id
  sev.sigev_notify_thread_id = tid;
#else
  sev._sigev_un._tid = tid;
#endif
  timer_t id;
  if (timer_create(CLOCK_THREAD_CPUTIME_ID, &sev, &id) == 0) {
    struct itimerspec its;
    its.it_interval.tv_sec = period_ns / 1000000000L;
    its.it_interval.tv_nsec = period_ns % 1000000000L;
    its.it_value = its.it_interval;
    if (timer_settime(id, 0, &its, nullptr) == 0) {
      bk.timers.push_back(Book::Timer{tid, id});
      g_mode.store(M_TIMER);
      return true;
    }
    timer_delete(id);
  }
  if (!bk.timers.empty()) return false;  // the other threads have timers: this one is not sampled
  struct itimerval itv;
  itv.it_interval.tv_sec = period_ns / 1000000000L;
  itv.it_interval.tv_usec = (period_ns % 1000000000L) / 1000;
  if (itv.it_interval.tv_sec == 0 && itv.it_interval.tv_usec == 0) itv.it_interval.tv_usec = 1;
  itv.it_value = itv.it_interval;
  if (setitimer(ITIMER_PROF, &itv, nullptr) != 0) return false;
  g_mode.store(M_ITIMER);
  return true;
}

void stop_locked(Book& bk) {
  if (g_active.load() && bk.cpu0 >= 0) bk.cpu_spent += cpu_now() - bk.cpu0;
  bk.cpu0 = -1;
  g_active.store(false);
  for (const Book::Timer& t : bk.timers) timer_delete(t.id);  // a deleted timer's pending signal is dropped with it
  bk.timers.clear();
  if (g_mode.load() == M_ITIMER) {
    struct itimerval zero;
    std::memset(&zero, 0, sizeof zero);
    setitimer(ITIMER_PROF, &zero, nullptr);
  }
  g_mode.store(M_NONE);
  if (bk.installed) {
    // A SIGPROF of ours still pending (the fallback's) would end the process under the default action: ignoring the signal discards
    // a pending one, then the previous action comes back.
    if (!(g_old.sa_flags & SA_SIGINFO) && g_old.sa_handler == SIG_DFL) {
      struct sigaction ign;
      std::memset(&ign, 0, sizeof ign);
      ign.sa_handler = SIG_IGN;
      sigemptyset(&ign.sa_mask);
      sigaction(SIGPROF, &ign, nullptr);
    }
    sigaction(SIGPROF, &g_old, nullptr);
    bk.installed = false;
  }
}

std::string hex_bytes(const std::vector<std::uint8_t>& b, std::size_t from, std::size_t to) {
  std::string s;
  char buf[4];
  for (std::size_t k = from; k < to && k < b.size(); ++k) {
    std::snprintf(buf, sizeof buf, "%02x", b[k]);
    if (!s.empty()) s += ' ';
    s += buf;
  }
  return s;
}

std::string shell_quote(const std::string& s) {
  std::string q = "'";
  for (char c : s) {
    if (c == '\'') q += "'\\''";
    else q += c;
  }
  return q + "'";
}

// The instructions of BYTES as objdump decodes them (Intel syntax), by offset; empty when objdump cannot be run.
std::map<std::uint32_t, std::string> objdump(const std::vector<std::uint8_t>& bytes) {
  std::map<std::uint32_t, std::string> out;
  const char* tmpdir = std::getenv("TMPDIR");
  std::string path = std::string(tmpdir && *tmpdir ? tmpdir : "/tmp") + "/nfcast-jitprof-XXXXXX";
  std::vector<char> pbuf(path.begin(), path.end());
  pbuf.push_back('\0');
  int fd = mkstemp(pbuf.data());
  if (fd < 0) return out;
  path = pbuf.data();
  bool ok = write(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
  close(fd);
  if (ok) {
    std::string cmd = "objdump -D -b binary -m i386:x86-64 -M intel " + shell_quote(path) + " 2>/dev/null";
    if (FILE* p = popen(cmd.c_str(), "r")) {
      char line[512];
      while (std::fgets(line, sizeof line, p)) {  // "   1c:\t48 01 c8             \tadd    rax,rcx"
        unsigned off;
        char colon;
        if (std::sscanf(line, " %x%c", &off, &colon) != 2 || colon != ':') continue;
        const char* t1 = std::strchr(line, '\t');
        const char* t2 = t1 ? std::strchr(t1 + 1, '\t') : nullptr;
        if (!t2) continue;  // the second line of a long instruction's bytes
        std::string text = t2 + 1;
        while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
        std::size_t sp;
        while ((sp = text.find("  ")) != std::string::npos) text.erase(sp, 1);
        out[off] = text;
      }
      pclose(p);
    }
  }
  unlink(path.c_str());
  return out;
}

double pct(std::uint64_t a, std::uint64_t b) { return b ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0; }

void at_exit_report() { prof::write_report(); }

// The instructions of a region with their samples: [starts[i], starts[i+1]) (the last one to the end of the code), the samples of
// their bytes, and the line of their first byte (Code::pc_lines). Called with the mutex held.
std::vector<prof::Insn> insns_of(const Region* r) {
  std::vector<std::uint32_t> st = r->starts;
  if (st.empty() || st[0] != 0) st.insert(st.begin(), 0);
  std::vector<prof::Insn> out;
  std::size_t li = 0;
  for (std::size_t i = 0; i < st.size(); ++i) {
    std::size_t end = i + 1 < st.size() ? st[i + 1] : r->len;
    if (st[i] >= r->len) break;
    prof::Insn in;
    in.offset = st[i];
    in.length = static_cast<std::uint32_t>(end - st[i]);
    for (std::size_t b = st[i]; b < end && b < r->len; ++b) in.samples += r->counts[b].load(std::memory_order_relaxed);
    while (li + 1 < r->lines.size() && r->lines[li + 1].pc <= st[i]) ++li;
    in.line = !r->lines.empty() && r->lines[li].pc <= st[i] ? r->lines[li].line : 0;
    out.push_back(in);
  }
  return out;
}

}  // namespace

void prof_register(Code& c) {
  prof::enable_from_env();
  if (!g_active.load() || !c.mem || c.code_bytes == 0) return;
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  arm_thread_locked(bk);
  int slot = -1;
  for (int k = 0; k < kSlots; ++k)
    if (!g_slots[k].load(std::memory_order_relaxed)) {
      slot = k;
      break;
    }
  if (slot < 0) {
    ++bk.dropped;
    return;
  }
  std::unique_ptr<Region> r(new Region);
  r->begin = reinterpret_cast<std::uintptr_t>(c.mem);
  r->len = c.code_bytes;
  r->counts.reset(new std::atomic<std::uint32_t>[c.code_bytes]());
  r->slot = slot;
  r->seq = ++bk.seq;
  r->name = c.name;
  r->symbol = c.symbol;
  const std::uint8_t* p = static_cast<const std::uint8_t*>(c.mem);
  r->bytes.assign(p, p + c.code_bytes);
  r->starts = c.insn_starts;
  r->lines = c.pc_lines;
  Region* rp = r.get();
  bk.regions.push_back(std::move(r));
  g_slots[slot].store(rp, std::memory_order_release);
  if (slot >= g_hw.load()) g_hw.store(slot + 1, std::memory_order_release);
  c.prof = rp;
}

void prof_unregister(Code& c) {
  if (!c.prof) return;
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  Region* r = static_cast<Region*>(c.prof);
  if (r->slot >= 0) g_slots[r->slot].store(nullptr, std::memory_order_release);
  r->slot = -1;
  c.prof = nullptr;
}

namespace prof {

bool available() { return true; }

bool start(int hz) {
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  if (!bk.installed) {
    bk.hz = hz < 1 ? kDefaultHz : hz > 100000 ? 100000 : hz;
    struct sigaction sa;
    std::memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_sigprof;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;  // a system call the signal interrupts goes on
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGPROF, &sa, &g_old) != 0) return false;
    bk.installed = true;
  }
  if (!g_active.load()) bk.cpu0 = cpu_now();
  g_active.store(true);
  if (!arm_thread_locked(bk)) {
    if (bk.timers.empty() && g_mode.load() == M_NONE) stop_locked(bk);
    return false;
  }
  return true;
}

void stop() {
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  stop_locked(bk);
}

bool running() { return g_active.load(); }

bool enable_from_env() {
  static std::once_flag once;
  bool started = false;
  std::call_once(once, [&started] {
    const char* e = std::getenv("NFCAST_JIT_PROFILE");
    if (!e || !*e || (e[0] == '0' && !e[1]) || running()) return;
    int hz = std::atoi(e);
    if (hz < 2) hz = kDefaultHz;
    if (start(hz)) {
      std::atexit(at_exit_report);
      started = true;
    }
  });
  return started;
}

Totals totals() {
  Totals t;
  t.total = g_total.load();
  t.outside = g_outside.load();
  t.in_jit = t.total >= t.outside ? t.total - t.outside : 0;
  return t;
}

std::uint64_t samples_of(const std::string& name) {
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  std::uint64_t n = 0;
  for (const auto& r : bk.regions)
    if (r->name.find(name) != std::string::npos) n += r->samples.load();
  return n;
}

void for_each_profile(const std::function<void(const RegionProfile&)>& f) {
  std::vector<RegionProfile> all;
  {
    Book& bk = book();
    std::lock_guard<std::mutex> lk(bk.mu);
    for (const auto& r : bk.regions) {
      RegionProfile p;
      p.name = r->name;
      p.symbol = r->symbol;
      p.seq = r->seq;
      p.freed = r->slot < 0;
      p.samples = r->samples.load();
      p.bytes = r->bytes;
      p.insns = insns_of(r.get());
      all.push_back(std::move(p));
    }
  }
  for (const RegionProfile& p : all) f(p);  // outside the lock: F may call the profiler
}

std::string report(const ReportOptions& o) {
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  Totals t = totals();
  std::string s;
  char buf[512];
  const char* how = g_mode.load() == M_ITIMER ? "process CPU time, setitimer" : "thread CPU time, timer_create";
  std::snprintf(buf, sizeof buf, "nfcast JIT profile: %llu samples at %d Hz (%s): %llu in compiled loops (%.1f%%), %llu outside (%.1f%%)\n",
                static_cast<unsigned long long>(t.total), bk.hz, how, static_cast<unsigned long long>(t.in_jit), pct(t.in_jit, t.total),
                static_cast<unsigned long long>(t.outside), pct(t.outside, t.total));
  s += buf;
  double cpu = bk.cpu_spent + (g_active.load() && bk.cpu0 >= 0 ? cpu_now() - bk.cpu0 : 0);
  if (cpu > 0) {  // the kernel checks CPU-time timers at its tick: a rate above the tick's (often 250 Hz) gives the tick's
    std::snprintf(buf, sizeof buf, "  %.3f s of process CPU time sampled: %.0f samples a second\n", cpu, static_cast<double>(t.total) / cpu);
    s += buf;
  }
  s += "  outside: the interpreter, the C tier, the helpers the loops call, the library (the stack is not walked)\n";
  std::vector<const Region*> rs;
  for (const auto& r : bk.regions) rs.push_back(r.get());
  std::stable_sort(rs.begin(), rs.end(), [](const Region* x, const Region* y) { return x->samples.load() > y->samples.load(); });
  int quiet = 0;
  for (const Region* r : rs) {
    std::uint64_t rn = r->samples.load();
    if (rn == 0 && !o.all) {
      ++quiet;
      continue;
    }
    std::snprintf(buf, sizeof buf, "\n[%u] %s: %zu bytes, %zu instructions, %llu samples (%.1f%% of all)%s\n", r->seq, r->name.c_str(),
                  r->len, r->starts.size(), static_cast<unsigned long long>(rn), pct(rn, t.total), r->slot < 0 ? ", code freed" : "");
    s += buf;
    // The instructions: [starts[i], starts[i+1]) (the last one to the end), each with the samples of its bytes and its line.
    std::vector<prof::Insn> ins = insns_of(r);
    std::size_t n = ins.size();
    std::vector<std::uint32_t> st(n);
    std::vector<std::uint64_t> cnt(n, 0);
    std::vector<int> line(n, 0);
    std::map<int, std::uint64_t> by_line;
    for (std::size_t i = 0; i < n; ++i) {
      st[i] = ins[i].offset;
      cnt[i] = ins[i].samples;
      line[i] = ins[i].line;
      by_line[line[i]] += cnt[i];
    }
    std::vector<std::pair<int, std::uint64_t>> lines(by_line.begin(), by_line.end());
    std::stable_sort(lines.begin(), lines.end(), [](const std::pair<int, std::uint64_t>& x, const std::pair<int, std::uint64_t>& y) {
      return x.second > y.second;
    });
    if (rn) {
      s += "    by line:";
      const char* sep = " ";
      for (const auto& l : lines) {
        if (!l.second) continue;
        std::snprintf(buf, sizeof buf, "%sline %d %.1f%%", sep, l.first, pct(l.second, rn));
        s += buf;
        sep = ", ";
      }
      s += "\n";
    }
    std::map<std::uint32_t, std::string> dis;
    if (o.disasm) {
      dis = objdump(r->bytes);
      if (dis.empty()) {
        s += "    (no disassembly: objdump could not be run)\n";
      } else {  // the encoder's instruction starts against objdump's: they must be the same offsets
        std::size_t differ = 0;
        for (std::uint32_t a : st)
          if (a < r->len && !dis.count(a)) ++differ;
        for (const auto& d : dis)
          if (d.first < r->len && !std::binary_search(st.begin(), st.end(), d.first)) ++differ;
        if (differ) {
          std::snprintf(buf, sizeof buf, "    objdump disagrees with the encoder's instruction starts at %zu offset(s)\n", differ);
          s += buf;
        }
      }
    }
    std::vector<char> show(n, o.context < 0 || (o.all && !rn) ? 1 : 0);
    if (o.context >= 0)
      for (std::size_t i = 0; i < n; ++i)
        if (cnt[i]) {
          std::size_t lo = i >= static_cast<std::size_t>(o.context) ? i - static_cast<std::size_t>(o.context) : 0;
          for (std::size_t k = lo; k < n && k <= i + static_cast<std::size_t>(o.context); ++k) show[k] = 1;
        }
    std::snprintf(buf, sizeof buf, "    %-6s  %-30s  %5s  %8s  %6s%s\n", "offset", "bytes", "line", "samples", "%", dis.empty() ? "" : "  instruction");
    s += buf;
    bool gap = false;
    for (std::size_t i = 0; i < n; ++i) {
      if (!show[i]) {
        gap = true;
        continue;
      }
      if (gap) s += "    ...\n";
      gap = false;
      std::size_t end = i + 1 < n ? st[i + 1] : r->len;
      std::string hx = hex_bytes(r->bytes, st[i], end);
      std::string cs = cnt[i] ? std::to_string(cnt[i]) : "";
      char ps[16] = "";
      if (cnt[i]) std::snprintf(ps, sizeof ps, "%5.1f%%", pct(cnt[i], rn));
      std::snprintf(buf, sizeof buf, "    %06x  %-30s  %5d  %8s  %6s", st[i], hx.c_str(), line[i], cs.c_str(), ps);
      s += buf;
      auto d = dis.find(st[i]);
      if (d != dis.end()) s += "  " + d->second;
      // trailing blanks of the columns left empty
      while (!s.empty() && s.back() == ' ') s.pop_back();
      s += "\n";
    }
    if (gap) s += "    ...\n";
  }
  if (quiet) {
    std::snprintf(buf, sizeof buf, "\n%d compiled loop(s) without samples:", quiet);
    s += buf;
    for (const Region* r : rs)
      if (!r->samples.load()) s += "\n  " + r->name;
    s += "\n";
  }
  if (bk.dropped) {
    std::snprintf(buf, sizeof buf, "%llu loop(s) not profiled: more than %d compiled loops were alive at once\n",
                  static_cast<unsigned long long>(bk.dropped), kSlots);
    s += buf;
  }
  return s;
}

void reset() {
  Book& bk = book();
  std::lock_guard<std::mutex> lk(bk.mu);
  // The freed records are in no slot, but a handler on another thread may have read one before it was cleared: wait for it.
  while (g_inflight.load(std::memory_order_acquire) != 0) sched_yield();
  std::vector<std::unique_ptr<Region>> keep;
  for (auto& r : bk.regions) {
    if (r->slot < 0) continue;
    for (std::size_t b = 0; b < r->len; ++b) r->counts[b].store(0, std::memory_order_relaxed);
    r->samples.store(0);
    keep.push_back(std::move(r));
  }
  bk.regions.swap(keep);
  g_total.store(0);
  g_outside.store(0);
  bk.dropped = 0;
}

#else  // not x86-64 Linux: the profiler is not available, and everything is a no-op

void prof_register(Code&) {}
void prof_unregister(Code&) {}

namespace prof {

bool available() { return false; }
bool start(int) { return false; }
void stop() {}
bool running() { return false; }
bool enable_from_env() { return false; }
Totals totals() { return Totals(); }
std::uint64_t samples_of(const std::string&) { return 0; }
void for_each_profile(const std::function<void(const RegionProfile&)>&) {}
std::string report(const ReportOptions&) { return "nfcast JIT profile: not available on this host (x86-64 Linux only)\n"; }
void reset() {}

#endif  // NFCAST_JIT_X64

std::string report() {
  ReportOptions o;
  if (const char* c = std::getenv("NFCAST_JIT_PROFILE_CONTEXT")) o.context = std::strcmp(c, "all") == 0 ? -1 : std::atoi(c);
  if (const char* d = std::getenv("NFCAST_JIT_PROFILE_DISASM")) o.disasm = d[0] && !(d[0] == '0' && !d[1]);
  if (const char* a = std::getenv("NFCAST_JIT_PROFILE_ALL")) o.all = a[0] && !(a[0] == '0' && !a[1]);
  return report(o);
}

void write_report() {
  stop();
  std::string r = report();
  FILE* out = stderr;
  const char* path = std::getenv("NFCAST_JIT_PROFILE_OUT");
  if (path && *path) {
    out = std::fopen(path, "w");
    if (!out) {
      std::fprintf(stderr, "nfcast JIT profile: cannot write %s; the report follows\n", path);
      out = stderr;
    }
  }
  std::fputs(r.c_str(), out);
  if (out != stderr) std::fclose(out);
  else std::fflush(stderr);
}

}  // namespace prof
}  // namespace jit
}  // namespace nfcast
