// dn2cpp addition, not part of the vendored nfcast sources (DN2CPP-VENDORED.md):
// the engine's tier hooks with tiering compiled out. nfcast_tier.cpp runs the
// nfcxx driver through POSIX process and pipe calls (pipe2, fork, dlopen) that
// only the Linux build provides, so the other platforms link this instead and
// every function is interpreted.
#include "nfcast_impl.hpp"
#include "nfcast_tier.hpp"

namespace nfcast {

bool tier_dispatch(State&, Closure*, Value*, int, Rets&) { return false; }
void tier_backedge(Frame&) {}
int tier_loop(Frame&, Node*, TierLoop*&, TierLoopState&, bool) { return 0; }
void tier_free(TierProto*) {}  // no TierProto is ever made without the tier
void tier_init_from_env(State&) {}
void tier_shutdown(State&) {}
// No compiled run is ever abandoned, so no native call waits to be replayed.
bool tier_replay(State&, Native*, Rets&) { return false; }

TierOptions State::tier_options() const {
  TierOptions off;
  off.mode = TierOptions::Off;
  return off;
}
void State::enable_tier(const TierOptions&) {}
void State::tier_wait() {}
std::vector<std::uint64_t> State::tier_merkle(const Value&, const Value*, int) { return {}; }
std::string State::tier_loops(const Value&) { return std::string(); }
std::string State::tier_state(const Value&) { return "ineligible: tiering is not built on this platform"; }

}  // namespace nfcast
