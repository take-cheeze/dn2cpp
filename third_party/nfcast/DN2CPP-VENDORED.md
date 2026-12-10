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
- Commit: `d2eeb4bce31d090d7a38d6d80e748de68ecf6fae` (nfcxx branch `claude/peaceful-edison-y3p1f1`: main
  plus the tier's native calls, until that is merged).
- License: MIT (`LICENSE`, copied from the repository root).

Every vendored file is byte-identical to that commit. `DN2CPP-VENDORED.md` is
the local provenance record.

## Build and retained files

The upstream layout is kept so relative includes stay intact:

- `lib/ast/`: `nfcast.hpp`, the implementation headers and includes, and the
  nine sources the interpreter links (`nfcast_core`, `_ops`, `_parse`,
  `_nodes`, `_lib`, `_bytecode`, and on Linux only `_tier`, `_jit` and
  `_jitprof`).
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

The natives the lowering calls (each member site's, `f32`, `fmod` and the
object constants') declare a tier signature (`Native::tier_sig`), so a lambda
that reads fields, calls methods or constructs objects tiers too: the native
code calls the members, and a run it abandons (a fault, a .NET exception, a
null target) is redone by the interpreter from the record of the calls it made,
so each member runs once (nfcxx `docs/notes/ast.md`, "Native calls"). A .NET
object is its address in the script and null is `0`, so object values are
integers the tier can type.
`DN2CPP_EXPR_DUMP=1` prints the nfcast source of each compiled expression to
stderr, which shows what a lambda was lowered to.
