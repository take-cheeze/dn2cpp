# Vendored nfcast

This directory contains nfcast, the Lua-subset AST interpreter from the nfcxx
repository (`lib/ast`), with the two headers and the one source it includes
from elsewhere in that tree. The dn2cpp runtime uses it to run
`Expression<TDelegate>.Compile()`: `Dn2Cpp.Runtime.ExpressionCompiler` lowers
an expression tree to nfcast source, and
`runtime/core/intrinsics/dn2cpp_expression.cpp` loads that source and binds a
delegate of the lambda's type to it.

## Version

- Upstream: https://github.com/take-cheeze/nfcxx
- Commit: `aed2346b3946e3f22f1a9a087890a5d2e6d866da`.
- License: MIT (`LICENSE`, copied from the repository root).

Every vendored file is byte-identical to that commit. `DN2CPP-VENDORED.md` is
the local provenance record.

## Build and retained files

The upstream layout is kept so relative includes stay intact:

- `lib/ast/`: `nfcast.hpp`, the implementation headers and includes, and the
  eight sources the interpreter links (`nfcast_core`, `_ops`, `_parse`,
  `_nodes`, `_lib`, `_tier`, `_jit`, `_bytecode`).
- `lib/eval/nfceval_build.hpp`: the driver invocation the tier uses.
- `tools/lua54bc/lua54_chunk.{hpp,cpp}`: the Lua 5.4 chunk reader behind
  `nfcast_bytecode.cpp`.

`runtime/CMakeLists.txt` builds them into the `dn2cpp_nfcast` static library
when `DN2CPP_USE_NFCAST` is ON (the default), with third-party warnings
suppressed. With the option OFF, `Expression.Compile` throws
PlatformNotSupportedException as it did before.

## Tiering

nfcast can compile a hot function to native code by running the nfcxx driver
and loading the result. Its own environment variables control this at run
time: `NFCAST_TIER=1` (or `async`) turns it on, `NFCXX` names the driver and
`NFCAST_TIER_THRESHOLD` sets the number of calls that make a function hot.
`nfcast_tier_rt.h` is found next to `nfcast_tier.cpp` in this tree. With
`NFCAST_TIER` unset, compiled expressions are only interpreted.

Tiering is built on Linux only: `nfcast_tier.cpp` and `nfcast_jit.cpp` run the
driver and load its output through Linux process, pipe and `dlopen` calls. On
other platforms `lib/ast/nfcast_tier_stub.cpp`, a dn2cpp addition rather than a
vendored file, provides the engine's tier hooks as no-ops, and every expression
is interpreted.

A lambda that calls a native (a member of a .NET object, a `float` rounding, or
`math.fmod`) stays interpreted; pure integer and `double` arithmetic tiers.
`DN2CPP_EXPR_DUMP=1` prints the nfcast source of each compiled expression to
stderr, which shows what a lambda was lowered to.
