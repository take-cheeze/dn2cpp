// nfcast JIT profile: a sampling profiler of the machine code of the loop JIT (nfcast_jit.hpp), per instruction (docs/notes/ast.md,
// "JIT profile"). Opt-in, built in, with no dependency: a CPU-time timer of the thread that runs the loops sends it SIGPROF about a
// thousand times a second; the handler reads the instruction pointer the signal interrupted and, when it is inside the code of a
// compiled loop, counts one sample at that byte of the loop's code. At the end a report names each loop, its samples, and its
// instructions (their bytes, the Lua line each does the work of, and their samples), so the hot instructions of a loop can be read
// off. The idea is that of a JVM agent that samples the instructions of JIT-compiled methods; nothing of its code is used here.
//
// Switched on by the environment (NFCAST_JIT_PROFILE=1, or =<hz>, read when the first loop is compiled; the report is written at exit)
// or by start() (the test driver's --jit-profile, tests/ast/jit.cpp). x86-64 Linux only, like the JIT: elsewhere available() is
// false, start() fails, every other function does nothing and the report says that the profiler is not available.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace nfcast {
namespace jit {

struct Code;

// The two hooks of the JIT (nfcast_jit.cpp): a loop's code is registered right after it is mapped read and execute, and unregistered
// in Code::~Code before it is unmapped. Both do nothing while the profiler is off; the first registration reads NFCAST_JIT_PROFILE
// (see enable_from_env). An unregistered code keeps its samples: the profiler keeps the record, with a copy of the bytes, for the report.
void prof_register(Code& c);
void prof_unregister(Code& c);

namespace prof {

constexpr int kDefaultHz = 997;  // a prime near 1 kHz, so that the samples do not beat with a loop whose period divides a millisecond

// True on x86-64 Linux (the hosts of the JIT).
bool available();

// Starts sampling at HZ samples a second of CPU time of the calling thread (and of every other thread that later compiles a loop):
// installs the SIGPROF handler and arms the thread's timer. The loops compiled from now on are profiled; one compiled before is not
// (its code was not registered). False when the profiler is not available or the handler or the timer could not be set up.
// Starting it again while it runs only arms the calling thread's timer.
bool start(int hz = kDefaultHz);

// Stops sampling: disarms the timers and puts the previous SIGPROF handler back. The samples are kept (report() still shows them).
void stop();

bool running();

// Reads NFCAST_JIT_PROFILE (once per process): when it is set to something other than "0" the profiler starts (its value is the rate
// when it is a number of 2 or more, else kDefaultHz) and the report is written at exit (std::atexit, write_report). True when it
// started the profiler. Called by the first prof_register, so that a program needs no change to be profiled.
bool enable_from_env();

// The samples so far: all of them, those inside the code of a loop, and the rest (the interpreter, the helpers the code calls, the
// library). TOTAL is IN_JIT + OUTSIDE.
struct Totals {
  std::uint64_t total = 0, in_jit = 0, outside = 0;
};
Totals totals();

// The samples of the loops whose name contains NAME (Code::name, "for loop at test:3 in main chunk"), live or freed.
std::uint64_t samples_of(const std::string& name);

// The profile as data, for an exporter (a profile file, a database): every loop registered since the last reset(), live or freed, in
// the order they were registered, with its instructions. Works after the sampling stopped (and at exit). F is called outside the
// profiler's lock, on copies, so it may call the profiler. The totals (samples in the loops, all samples) are totals().
struct Insn {
  std::uint32_t offset = 0;  // in the code
  std::uint32_t length = 0;  // bytes
  int line = 0;              // the Lua line it does the work of (Code::pc_lines), 0 when none is known
  std::uint64_t samples = 0;
};
struct RegionProfile {
  std::string name;  // Code::name
  std::string symbol;  // Code::symbol ("nfcast_jit:<chunk>:<line>:<kind>"), the name perf and lib/prof know it by
  unsigned seq = 0;  // 1 for the first loop registered, then 2, ... (two loops may have one name: a loop compiled again)
  bool freed = false;  // its Code is gone (the bytes are the copy made at registration)
  std::uint64_t samples = 0;
  std::vector<std::uint8_t> bytes;  // the code (Code::code_bytes of them)
  std::vector<Insn> insns;          // ascending, covering the bytes
};
void for_each_profile(const std::function<void(const RegionProfile&)>& f);

// The report. CONTEXT: the instructions shown are those with samples and CONTEXT instructions before and after each, a negative
// CONTEXT shows them all. DISASM: when objdump is on the PATH, each instruction is also shown as objdump decodes it (the bytes are
// written to a temporary file for it; a line says so if objdump splits the code at other offsets than the encoder's marks); without
// objdump the column is left out. ALL: the loops without samples are shown too, with every instruction (else they are only named).
struct ReportOptions {
  int context = 2;
  bool disasm = false;
  bool all = false;
};
std::string report(const ReportOptions& o);
// With the options of the environment: NFCAST_JIT_PROFILE_CONTEXT=<n> (or "all"), NFCAST_JIT_PROFILE_DISASM=1, NFCAST_JIT_PROFILE_ALL=1.
std::string report();

// Writes report() to the file NFCAST_JIT_PROFILE_OUT names, or to stderr when it is unset (stops the profiler first).
void write_report();

// Forgets every sample and every freed loop (the loops still registered stay, with no samples). For the tests.
void reset();

}  // namespace prof
}  // namespace jit
}  // namespace nfcast
