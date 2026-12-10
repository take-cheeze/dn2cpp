// dn2cpp_expression.cpp — Expression<TDelegate>.Compile() over the vendored nfcast
// interpreter (third_party/nfcast/DN2CPP-VENDORED.md).
//
// The transpiler routes Compile to Dn2Cpp.Runtime.ExpressionCompiler, a managed
// walker that lowers the tree to nfcast source: a chunk that takes the compiled
// lambda's handle and returns one function whose parameters are the lambda's. Its
// last step, ExpressionRuntime.MakeDelegate, lowers to dn2cpp_expr_make_delegate
// below, which loads the chunk and binds a delegate of the lambda's type to the
// function it returns. The delegate is a reflection-bound one (dn2cpp_delegate_create's
// node and trampoline) in the DN2CPP_DGBIND_DYNAMIC mode: the dgrefl_* trampoline of
// the delegate's Invoke shape boxes the arguments, and dn2cpp_reflbind_invoke hands
// them here.
//
// A kind string names values crossing the bridge, one letter each: b bool, i int,
// l long, f float, d double, o anything else (a reference, or a boxed value), and
// for a return v void. The lambda's has one letter per parameter and one for the
// return; a member site's is "<parameters>><result>".
//
// A .NET object is an integer in the script: its address, nil for null. The script
// cannot keep it alive, so every object handed to the script is also rooted until
// the outermost call returns, and the lambda's constants array roots the objects
// its source names. Members run through reflection (natives __fld, __inv, __new),
// on rows the transpile kept for the expression tree's member tokens.
//
// One interpreter serves the process, behind a recursive lock (a compiled lambda
// may run another from a member it calls). nfcast's tier compiles hot lambdas to
// native code when the environment asks for it: NFCAST_TIER=1 (or async) turns it
// on, NFCXX names the nfcxx driver, NFCAST_TIER_THRESHOLD sets the call count. A
// lambda that reaches a member through a native stays interpreted.

#include "dn2cpp_core.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#ifdef DN2CPP_USE_NFCAST
#include "nfcast.hpp"
#endif

#ifdef DN2CPP_USE_NFCAST
namespace
{

struct Dn2CppExprLambda : Dn2CppObject
{
    // The objects the source names (ExpressionCompiler's constants): member
    // handles, their argument buffers and object constants. nfcast's heap is not
    // scanned by the collector, so this is what keeps them alive.
    Dn2CppArrayRef* constants;
    int32_t pin;
    int32_t paramCount;
    // The kinds, paramCount + 1 letters (the return last), NUL-terminated.
    char kinds[16];
};

const Dn2CppTypeInfo dn2cpp_expr_lambda_type = { "<CompiledExpression>", nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (int32_t)sizeof(Dn2CppExprLambda), 0, 0, 0, 0, 0, nullptr };

std::recursive_mutex& expr_lock()
{
    static std::recursive_mutex m;
    return m;
}

// Objects the running calls handed to the script: pinned (scanned, never
// collected) storage, emptied when the outermost call returns.
struct Roots
{
    Dn2CppObject** slots = nullptr;
    size_t count = 0, capacity = 0;
    int depth = 0;
    void add(Dn2CppObject* o)
    {
        if (o == nullptr)
            return;
        if (count == capacity)
        {
            size_t n = capacity == 0 ? 64 : capacity * 2;
            auto** grown = static_cast<Dn2CppObject**>(dn2cpp_alloc_pinned(n * sizeof(Dn2CppObject*)));
            if (count != 0)
                std::memcpy(grown, slots, count * sizeof(Dn2CppObject*));
            std::memset(grown + count, 0, (n - count) * sizeof(Dn2CppObject*));
            if (slots != nullptr)
                dn2cpp_free_pinned(slots);
            slots = grown;
            capacity = n;
        }
        slots[count++] = o;
    }
    void clear()
    {
        if (count != 0)
            std::memset(slots, 0, count * sizeof(Dn2CppObject*));
        count = 0;
    }
};

Roots& expr_roots()
{
    static Roots r;
    return r;
}

template <class T>
T unbox_as(Dn2CppObject* box)
{
    T v{};
    if (box != nullptr)
        std::memcpy(&v, reinterpret_cast<char*>(box) + sizeof(Dn2CppObject), sizeof(T));
    return v;
}

double as_double(const nfcast::Value& v)
{
    return v.t == nfcast::T_INT ? static_cast<double>(v.i) : v.d;
}

int64_t as_integer(const nfcast::Value& v)
{
    return v.t == nfcast::T_INT ? v.i : static_cast<int64_t>(v.d);
}

Dn2CppObject* as_object(const nfcast::Value& v)
{
    return v.t == nfcast::T_INT ? reinterpret_cast<Dn2CppObject*>(static_cast<intptr_t>(v.i)) : nullptr;
}

nfcast::Value object_value(Dn2CppObject* o)
{
    if (o == nullptr)
        return nfcast::Value();
    expr_roots().add(o);
    return nfcast::Value::integer(static_cast<int64_t>(reinterpret_cast<intptr_t>(o)));
}

// A boxed (or, for 'o', referenced) value to the script.
nfcast::Value to_script(char kind, Dn2CppObject* box)
{
    switch (kind)
    {
    case 'b': return nfcast::Value::boolean(unbox_as<uint8_t>(box) != 0);
    case 'i': return nfcast::Value::integer(unbox_as<int32_t>(box));
    case 'l': return nfcast::Value::integer(unbox_as<int64_t>(box));
    case 'f': return nfcast::Value::number(unbox_as<float>(box));
    case 'd': return nfcast::Value::number(unbox_as<double>(box));
    case 'o': return object_value(box);
    default: return nfcast::Value();
    }
}

// A script value boxed as `kind`; `ti` is the box's type, or null for the
// primitive kinds' own.
Dn2CppObject* from_script(char kind, const Dn2CppTypeInfo* ti, const nfcast::Value& v)
{
    switch (kind)
    {
    case 'b': { uint8_t b = v.truthy() ? 1 : 0; return dn2cpp_box(ti ? ti : &dn2cpp_bool_type, &b, sizeof b); }
    case 'i': { int32_t x = static_cast<int32_t>(as_integer(v)); return dn2cpp_box(ti ? ti : &dn2cpp_int32_type, &x, sizeof x); }
    case 'l': { int64_t x = as_integer(v); return dn2cpp_box(ti ? ti : &dn2cpp_int64_type, &x, sizeof x); }
    case 'f': { float x = static_cast<float>(as_double(v)); return dn2cpp_box(ti ? ti : &dn2cpp_single_type, &x, sizeof x); }
    case 'd': { double x = as_double(v); return dn2cpp_box(ti ? ti : &dn2cpp_double_type, &x, sizeof x); }
    case 'o': return as_object(v);
    default:
        dn2cpp_throw_platform_not_supported("Compiled expression: a value of this type is not supported");
    }
}

// The lowering's f32, for float results: rounds to single precision.
void expr_f32(nfcast::State& S, nfcast::Args a, nfcast::Rets& r, nfcast::Native&)
{
    nfcast::Value v = a[0];
    if (v.t != nfcast::T_INT && v.t != nfcast::T_FLT)
        S.rt_error("f32: a number expected");
    r.push(nfcast::Value::number(static_cast<float>(as_double(v))));
}

// A member site's operands: (lambda, k, kinds, ...). Constant k is the member,
// k + 1 its argument buffer (an object[] as long as its parameter list). The
// kinds start with '.' for an instance member.
struct Site
{
    Dn2CppObject* member;
    Dn2CppArrayRef* buffer;
    std::string_view kinds;
    char result;
    bool instance;
};

Site site_of(nfcast::State& S, nfcast::Args a, int params)
{
    auto* lam = reinterpret_cast<Dn2CppExprLambda*>(as_object(a[0]));
    int64_t k = as_integer(a[1]);
    if (lam == nullptr || lam->constants == nullptr || k < 0 || k + 1 >= lam->constants->length || a[2].t != nfcast::T_STR)
        S.rt_error("bad member site");
    Site s;
    s.member = lam->constants->data[k];
    s.buffer = reinterpret_cast<Dn2CppArrayRef*>(lam->constants->data[k + 1]);
    s.kinds = a[2].s()->view();
    s.instance = !s.kinds.empty() && s.kinds[0] == '.';
    if (s.instance)
        s.kinds.remove_prefix(1);
    size_t arrow = s.kinds.find('>');
    if (arrow == std::string_view::npos || static_cast<int>(arrow) != params || arrow + 2 != s.kinds.size())
        S.rt_error("bad member site kinds");
    s.result = s.kinds[arrow + 1];
    return s;
}

void fill_arguments(nfcast::State& S, const Site& s, nfcast::Args a, int first)
{
    int n = static_cast<int>(s.kinds.find('>'));
    if (s.buffer == nullptr || s.buffer->length != n)
        S.rt_error("bad member site buffer");
    for (int i = 0; i < n; i++)
        dn2cpp_gc_store_ref(&s.buffer->data[i], from_script(s.kinds[i], nullptr, a[first + i]));
}

void push_result(nfcast::Rets& r, char kind, Dn2CppObject* box)
{
    if (kind != 'v')
        r.push(to_script(kind, box));
}

// __fld(lambda, k, ">kind", target): FieldInfo.GetValue; a null target reads a static.
void expr_fld(nfcast::State& S, nfcast::Args a, nfcast::Rets& r, nfcast::Native&)
{
    Site s = site_of(S, a, 0);
    if (s.instance && as_object(a[3]) == nullptr)
        dn2cpp_throw_null_reference();
    Dn2CppObject* value = dn2cpp_fieldref_get_value(reinterpret_cast<Dn2CppFieldRef*>(s.member), as_object(a[3]));
    push_result(r, s.result, value);
}

// __inv(lambda, k, kinds, target, args...): MethodInfo.Invoke, exceptions unwrapped.
void expr_inv(nfcast::State& S, nfcast::Args a, nfcast::Rets& r, nfcast::Native&)
{
    Site s = site_of(S, a, static_cast<int>(a.n) - 4);
    if (s.instance && as_object(a[3]) == nullptr)
        dn2cpp_throw_null_reference();
    fill_arguments(S, s, a, 4);
    Dn2CppObject* value = dn2cpp_methodref_invoke(reinterpret_cast<Dn2CppMethodRef*>(s.member), as_object(a[3]),
                                                  s.buffer, false);
    push_result(r, s.result, value);
}

// __new(lambda, k, kinds, args...): ConstructorInfo.Invoke, exceptions unwrapped.
void expr_new(nfcast::State& S, nfcast::Args a, nfcast::Rets& r, nfcast::Native&)
{
    Site s = site_of(S, a, static_cast<int>(a.n) - 3);
    fill_arguments(S, s, a, 3);
    Dn2CppObject* value = dn2cpp_ctorref_invoke(reinterpret_cast<Dn2CppMethodRef*>(s.member), s.buffer, false);
    push_result(r, s.result, value);
}

// __obj(lambda, k): the object constant k.
void expr_obj(nfcast::State& S, nfcast::Args a, nfcast::Rets& r, nfcast::Native&)
{
    auto* lam = reinterpret_cast<Dn2CppExprLambda*>(as_object(a[0]));
    int64_t k = as_integer(a[1]);
    if (lam == nullptr || lam->constants == nullptr || k < 0 || k >= lam->constants->length)
        S.rt_error("bad constant");
    r.push(object_value(lam->constants->data[k]));
}

nfcast::State& expr_state()
{
    static nfcast::State* S = [] {
        auto* s = new nfcast::State();
        s->open_libs();
        auto def = [s](const char* name, nfcast::NativeFn fn) {
            s->globals->set_str(*s, s->str(name), nfcast::Value::function(s->new_native(fn, name)));
        };
        def("__dn2cpp_f32", expr_f32);
        def("__dn2cpp_fld", expr_fld);
        def("__dn2cpp_inv", expr_inv);
        def("__dn2cpp_new", expr_new);
        def("__dn2cpp_obj", expr_obj);
        return s;
    }();
    return *S;
}

std::string utf8_of(Dn2CppString* s)
{
    if (s == nullptr)
        return {};
    int32_t n = dn2cpp_string_to_utf8(s, nullptr, 0);
    std::string out(static_cast<size_t>(n > 0 ? n : 0), '\0');
    if (n > 0)
        dn2cpp_string_to_utf8(s, out.data(), n);
    return out;
}

// Restores the interpreter after an error escaped a call, as pcall does, and
// empties the roots when the outermost call ends.
struct CallGuard
{
    nfcast::State& S;
    nfcast::Frame* cur;
    int depth, pcallDepth;
    nfcast::Value* top;
    nfcast::Node* where;
    nfcast::Native* native;
    bool nfn;
    explicit CallGuard(nfcast::State& s)
        : S(s), cur(s.cur), depth(s.depth), pcallDepth(s.pcall_depth), top(s.top),
          where(s.call_where), native(s.cur_native), nfn(s.nfn)
    {
        // No traceback is collected for an error the bridge converts.
        ++S.pcall_depth;
        ++expr_roots().depth;
    }
    void restore()
    {
        S.cur = cur;
        S.depth = depth;
        S.top = top;
        S.call_where = where;
        S.cur_native = native;
        S.nfn = nfn;
    }
    ~CallGuard()
    {
        S.pcall_depth = pcallDepth;
        if (--expr_roots().depth == 0)
            expr_roots().clear();
    }
};

// The lowering raises .NET's exceptions as faults nfcast's tier also stops on
// (ExpressionCompiler's prelude); an index of nil is a member read through a null
// reference. Any other error is a fault of the lowering.
[[noreturn]] void raise_script_error(nfcast::State& S, const nfcast::Value& v)
{
    std::string msg = v.t == nfcast::T_STR ? std::string(v.s()->view()) : S.tostring(v);
    if (msg.find("'n//0'") != std::string::npos || msg.find("'n%0'") != std::string::npos
        || msg.find("divide by zero") != std::string::npos)
        dn2cpp_throw_divide_by_zero();
    if (msg.find("'for' step is zero") != std::string::npos)
        dn2cpp_overflow();
    msg = "Compiled expression failed: " + msg;
    dn2cpp_throw_invalid_operation_msg(msg.c_str());
}

void call_guarded(nfcast::State& S, const nfcast::Value& fn, const nfcast::Value* args, int n, nfcast::Rets& out)
{
    CallGuard guard(S);
    try
    {
        S.call(fn, args, n, out);
    }
    catch (nfcast::Thrown& t)
    {
        guard.restore();
        nfcast::Value v = t.v;
        raise_script_error(S, v);
    }
    catch (...)
    {
        guard.restore();
        throw;
    }
}

} // namespace

Dn2CppObject* dn2cpp_expr_make_delegate(Dn2CppType* delegateType, Dn2CppString* source,
                                        Dn2CppString* signature, Dn2CppArrayRef* constants)
{
    std::string code = utf8_of(source);
    std::string kinds = utf8_of(signature);
    // DN2CPP_EXPR_DUMP=1 prints each lowered lambda to stderr.
    if (const char* dump = std::getenv("DN2CPP_EXPR_DUMP"); dump != nullptr && dump[0] == '1')
        std::fprintf(stderr, "-- expression (%s)\n%s", kinds.c_str(), code.c_str());
    const Dn2CppTypeInfo* dti = dn2cpp_type_require(delegateType);
    Dn2CppMetadataHandle<Dn2CppMethodInfo> inv = dn2cpp_delegate_invoke_row(dti);
    if (inv == nullptr)
        dn2cpp_throw_platform_not_supported(
            "Expression.Compile: the delegate type carries no reflected Invoke row in this image");
    void* tramp = nullptr;
    for (int32_t i = 0; i < dn2cpp_delegate_refl_registry_count; i++)
        if (dn2cpp_delegate_refl_registry[i].ti == dti)
        {
            tramp = dn2cpp_delegate_refl_registry[i].tramp;
            break;
        }
    if (tramp == nullptr)
        dn2cpp_throw_platform_not_supported(
            "Expression.Compile: the delegate type is not in this image's reflection-bind registry");
    if (kinds.size() != static_cast<size_t>(inv->paramCount) + 1 || kinds.size() >= sizeof(Dn2CppExprLambda::kinds))
        dn2cpp_throw_platform_not_supported("Expression.Compile: the lambda's signature does not match its delegate type");

    auto* lam = static_cast<Dn2CppExprLambda*>(dn2cpp_alloc(sizeof(Dn2CppExprLambda)));
    lam->type = &dn2cpp_expr_lambda_type;
    dn2cpp_gc_store_ref(reinterpret_cast<Dn2CppObject**>(&lam->constants), reinterpret_cast<Dn2CppObject*>(constants));
    lam->paramCount = inv->paramCount;
    std::memcpy(lam->kinds, kinds.c_str(), kinds.size() + 1);
    {
        std::lock_guard<std::recursive_mutex> hold(expr_lock());
        nfcast::State& S = expr_state();
        std::string err;
        nfcast::Closure* chunk = S.load(code, "=expression", &err);
        if (chunk == nullptr)
        {
            err = "Expression.Compile: the lowered source does not load: " + err;
            dn2cpp_throw_invalid_operation_msg(err.c_str());
        }
        nfcast::Rets r;
        nfcast::Value self = nfcast::Value::integer(static_cast<int64_t>(reinterpret_cast<intptr_t>(lam)));
        call_guarded(S, nfcast::Value::function(chunk), &self, 1, r);
        // The pin is the function's only root in nfcast's heap; the lambda keeps it
        // for the life of the process.
        lam->pin = S.pin(r.first());
    }

    auto* node = static_cast<Dn2CppReflBind*>(dn2cpp_alloc(sizeof(Dn2CppReflBind)));
    node->type = &dn2cpp_reflbind_type;
    node->method = inv;
    dn2cpp_gc_store_ref(&node->target, reinterpret_cast<Dn2CppObject*>(lam));
    node->parameters = inv->parameters;
    node->declaring = dti;
    node->slot = -1;
    node->mode = DN2CPP_DGBIND_DYNAMIC;
    node->virtualRow = 0;
    node->fault = DN2CPP_DGBIND_FAULT_NONE;
    node->slotKind = DN2CPP_DGBIND_SLOT_CLASS;
    size_t sz = sizeof(Dn2CppDelegate);
    if (dti->instanceSize > 0 && static_cast<size_t>(dti->instanceSize) > sz)
        sz = static_cast<size_t>(dti->instanceSize);
    auto* dg = static_cast<Dn2CppDelegate*>(dn2cpp_alloc(sz));
    dg->type = dti;
    dn2cpp_gc_store_ref(&dg->target, reinterpret_cast<Dn2CppObject*>(node));
    dg->method = tramp;
    dg->prev = nullptr;
    return reinterpret_cast<Dn2CppObject*>(dg);
}

Dn2CppObject* dn2cpp_expr_invoke(Dn2CppReflBind* ctx, Dn2CppObject** argv)
{
    auto* lam = reinterpret_cast<Dn2CppExprLambda*>(ctx->target);
    char ret = lam->kinds[lam->paramCount];
    std::lock_guard<std::recursive_mutex> hold(expr_lock());
    nfcast::State& S = expr_state();
    nfcast::Value args[sizeof(Dn2CppExprLambda::kinds)];
    // Rooted for the call: argv itself lives on the trampoline's frame.
    ++expr_roots().depth;
    struct Leave { ~Leave() { if (--expr_roots().depth == 0) expr_roots().clear(); } } leave;
    for (int32_t k = 0; k < lam->paramCount; k++)
        args[k] = to_script(lam->kinds[k], argv[k]);
    nfcast::Rets r;
    call_guarded(S, S.pinned(lam->pin), args, lam->paramCount, r);
    if (ret == 'v')
        return nullptr;
    const Dn2CppTypeInfo* rt = ctx->method->returnType;
    if (ret == 'o')
        return as_object(r.first());
    return from_script(ret, rt, r.first());
}

#else

Dn2CppObject* dn2cpp_expr_make_delegate(Dn2CppType*, Dn2CppString*, Dn2CppString*, Dn2CppArrayRef*)
{
    dn2cpp_throw_platform_not_supported(
        "Expression.Compile requires the nfcast interpreter (configure the runtime with DN2CPP_USE_NFCAST=ON)");
}

Dn2CppObject* dn2cpp_expr_invoke(Dn2CppReflBind*, Dn2CppObject**)
{
    dn2cpp_throw_platform_not_supported("Expression.Compile requires the nfcast interpreter");
}

#endif
