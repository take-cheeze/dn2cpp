using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq.Expressions;
using System.Reflection;
using System.Text;

namespace Dn2Cpp.Runtime;

/// <summary>
/// The native half of <see cref="ExpressionCompiler"/>. An intrinsic type: each call
/// lowers to its dn2cpp_expr_* runtime function (runtime/core/intrinsics/
/// dn2cpp_expression.cpp), and the managed bodies only run under CoreCLR, which
/// never calls them.
/// </summary>
public static class ExpressionRuntime
{
    /// <summary>Binds a delegate of <paramref name="delegateType"/> to the function
    /// the nfcast chunk <paramref name="source"/> returns. <paramref name="signature"/>
    /// has one letter per parameter and one for the return (see
    /// <see cref="ExpressionCompiler"/>); <paramref name="constants"/> holds the
    /// objects the source reads.</summary>
    public static Delegate MakeDelegate(Type delegateType, string source, string signature, object[] constants) =>
        throw new NotSupportedException("ExpressionRuntime.MakeDelegate is a dn2cpp intrinsic");
}

/// <summary>
/// <c>Expression&lt;TDelegate&gt;.Compile()</c> and <c>LambdaExpression.Compile()</c>
/// in a transpiled program: the transpiler routes every call of them here. The tree
/// is lowered to the source of an nfcast function (a Lua subset, run by the
/// interpreter vendored in third_party/nfcast) and bound to a delegate of the
/// lambda's type. A tree this lowering does not cover keeps the
/// PlatformNotSupportedException a call of Compile threw before.
/// </summary>
/// <remarks>
/// The lowering keeps .NET's semantics where Lua's differ: 32-bit integer results
/// wrap at 32 bits, integer division truncates and faults on zero, the remainder
/// takes the sign of the dividend, a float result is rounded to single precision,
/// a conversion from a floating value truncates and saturates, and the checked
/// forms raise OverflowException. The runtime turns the fault the source raises
/// into the exception .NET throws (see the prelude).
/// <para>Fields, properties, methods and constructors run through reflection on the
/// rows the transpile keeps for the tree's member tokens. A .NET object is its
/// address in the script (0 for null); the chunk's argument L names the compiled lambda, whose
/// constants (<see cref="Lowering.Constants"/>) hold each member, an argument buffer
/// for it and the object constants.</para>
/// </remarks>
public static class ExpressionCompiler
{
    public static TDelegate Compile<TDelegate>(Expression<TDelegate> expression) where TDelegate : Delegate =>
        (TDelegate)CompileLambda(expression);

    public static Delegate CompileLambda(LambdaExpression expression)
    {
        if (expression is null)
            throw new NullReferenceException();
        var lowering = new Lowering();
        string source = lowering.Lower(expression, out string signature);
        return ExpressionRuntime.MakeDelegate(expression.Type, source, signature, lowering.Constants.ToArray());
    }

    // The helpers raise only faults nfcast's tier also stops on, so a lambda that
    // uses them still compiles to native code: an integer // or % by zero is
    // DivideByZeroException, and a numeric for with a zero step (overflow()) is
    // OverflowException. f32, fmod and the member sites are native functions with
    // a tier signature, which nfcast's tier calls from native code (each member
    // site is a native of its own, made by __site from its kinds, so its signature
    // is fixed).
    private const string Prelude = @"local L = ...
local math_huge = math.huge
local f32, fmod, __obj, __site = __dn2cpp_f32, __dn2cpp_fmod, __dn2cpp_obj, __dn2cpp_site
local function w32(x) return ((x + 2147483648) & 4294967295) - 2147483648 end
local function overflow() for _ = 1, 1, 0 do end return 0 end
local function ck32(x) if x < -2147483648 or x > 2147483647 then return overflow() end return x end
local function idiv(a, b, min)
  if b == -1 then if a == min then return overflow() end return -a end
  local q = a // b
  if q < 0 and q * b ~= a then q = q + 1 end
  return q
end
local function irem(a, b, min)
  if b == -1 then if a == min then return overflow() end return 0 end
  local r = a % b
  if r ~= 0 and (r < 0) ~= (a < 0) then r = r - b end
  return r
end
local function sar(a, n) if n == 63 then if a < 0 then return -1 end return 0 end return a // (1 << n) end
local function add64c(a, b) local r = a + b if (b > 0 and r < a) or (b < 0 and r > a) then return overflow() end return r end
local function sub64c(a, b) local r = a - b if (b < 0 and r < a) or (b > 0 and r > a) then return overflow() end return r end
local function mul64c(a, b)
  if a == 0 or b == 0 then return 0 end
  if (a == -1 and b == math.mininteger) or (b == -1 and a == math.mininteger) then return overflow() end
  local r = a * b
  if r // b ~= a then return overflow() end
  return r
end
local function trunc(x, lo, hi, checked)
  if x ~= x then if checked then return overflow() end return 0 end
  if x <= lo - 1.0 or x >= hi + 1.0 then
    if checked then return overflow() end
    if x < 0 then return lo end
    return hi
  end
  local t = 0.0
  if x >= 0 then t = x // 1 else t = -((-x) // 1) end
  return t | 0
end
local function band(a, b) return a and b end
local function bor(a, b) return a or b end
";

    private sealed class Lowering
    {
        internal readonly List<object> Constants = new();
        private readonly Dictionary<ParameterExpression, string> _parameters = new();
        // One native per distinct (operation, kinds): its local's name, in order.
        private readonly Dictionary<string, string> _sites = new();
        private readonly StringBuilder _siteLocals = new();
        private StringBuilder _out = new();
        private int _temps;
        private string _indent = "  ";

        internal string Lower(LambdaExpression lambda, out string signature)
        {
            var sig = new StringBuilder();
            var names = new List<string>();
            foreach (var p in lambda.Parameters)
            {
                if (p.IsByRef)
                    throw Unsupported("a by-reference parameter");
                string name = "p" + names.Count.ToString(CultureInfo.InvariantCulture);
                _parameters[p] = name;
                names.Add(name);
                sig.Append(KindOf(p.Type));
            }
            sig.Append(lambda.ReturnType == typeof(void) ? 'v' : KindOf(lambda.ReturnType));
            signature = sig.ToString();

            string result = Emit(lambda.Body);
            var src = new StringBuilder(Prelude);
            src.Append(_siteLocals);
            src.Append("return function(").Append(string.Join(", ", names)).Append(")\n");
            src.Append(_out);
            if (lambda.ReturnType == typeof(void))
                src.Append("  local _ = ").Append(result).Append("\nend\n");
            else
                src.Append("  return ").Append(result).Append("\nend\n");
            return src.ToString();
        }

        private static PlatformNotSupportedException Unsupported(string what) =>
            new("Expression.Compile: " + what + " is not supported by dn2cpp's expression compiler");

        // 'o' is any other type the script only passes along: a reference, or a
        // boxed value. A primitive without arithmetic here, a pointer and a
        // by-reference type are refused.
        private static char KindOf(Type t)
        {
            if (t == typeof(bool)) return 'b';
            if (t == typeof(int)) return 'i';
            if (t == typeof(long)) return 'l';
            if (t == typeof(float)) return 'f';
            if (t == typeof(double)) return 'd';
            if (t.IsPrimitive || t.IsPointer || t.IsByRef || t == typeof(void))
                throw Unsupported("a value of type " + t.FullName);
            return 'o';
        }

        // The native of a member site: __site(op, kinds) at the top of the chunk, an
        // upvalue of the lambda.
        private string Site(string op, string kinds)
        {
            string key = op + " " + kinds;
            if (!_sites.TryGetValue(key, out string? name))
            {
                if (_sites.Count >= 120)
                    throw Unsupported("an expression with this many distinct member signatures");
                name = "__" + op + _sites.Count.ToString(CultureInfo.InvariantCulture);
                _sites[key] = name;
                _siteLocals.Append("local ").Append(name).Append(" = __site('").Append(op).Append("', '")
                    .Append(kinds).Append("')\n");
            }
            return name;
        }

        // A member site: the member and its argument buffer, at k and k + 1.
        private int Member(object member, int parameters)
        {
            int k = Constants.Count;
            Constants.Add(member);
            Constants.Add(new object[parameters]);
            return k;
        }

        private static string K(int k) => k.ToString(CultureInfo.InvariantCulture);

        // The kinds of a member site: '.' first for an instance member (a null target
        // is NullReferenceException), then the parameters', '>' and the result's.
        private static string SiteKinds(bool instance, ParameterInfo[] parameters, Type result)
        {
            var sb = new StringBuilder();
            if (instance)
                sb.Append('.');
            foreach (var p in parameters)
            {
                if (p.ParameterType.IsByRef)
                    throw Unsupported("a by-reference parameter of a called member");
                sb.Append(KindOf(p.ParameterType));
            }
            sb.Append('>').Append(result == typeof(void) ? 'v' : KindOf(result));
            return sb.ToString();
        }

        private string Arguments(IReadOnlyList<Expression> arguments)
        {
            var sb = new StringBuilder();
            foreach (var a in arguments)
                sb.Append(", ").Append(Emit(a));
            return sb.ToString();
        }

        private string Invoke(MethodInfo method, string target, IReadOnlyList<Expression> arguments)
        {
            if (method.ContainsGenericParameters)
                throw Unsupported("an open generic method");
            var parameters = method.GetParameters();
            string kinds = SiteKinds(!method.IsStatic, parameters, method.ReturnType);
            string args = Arguments(arguments);
            int k = Member(method, parameters.Length);
            return Site("inv", kinds) + "(L, " + K(k) + ", " + target + args + ")";
        }

        private string MemberAccess(MemberExpression m)
        {
            string target = m.Expression is null ? "0" : Emit(m.Expression);
            switch (m.Member)
            {
                case FieldInfo field:
                {
                    string kinds = (field.IsStatic ? "" : ".") + ">" + KindOf(field.FieldType);
                    int k = Member(field, 0);
                    return Site("fld", kinds) + "(L, " + K(k) + ", " + target + ")";
                }
                case PropertyInfo property:
                {
                    var getter = property.GetGetMethod(nonPublic: true)
                        ?? throw Unsupported("a property without a getter");
                    if (getter.GetParameters().Length != 0)
                        throw Unsupported("an indexed property");
                    string kinds = SiteKinds(!getter.IsStatic, Array.Empty<ParameterInfo>(), property.PropertyType);
                    int k = Member(getter, 0);
                    return Site("inv", kinds) + "(L, " + K(k) + ", " + target + ")";
                }
                default:
                    throw Unsupported("a member access of " + m.Member.MemberType);
            }
        }

        // Math members with a Lua twin of the same result run without reflection.
        private string? MathCall(MethodCallExpression c)
        {
            if (c.Method.DeclaringType != typeof(Math))
                return null;
            var ps = c.Method.GetParameters();
            foreach (var p in ps)
                if (p.ParameterType != typeof(double))
                    return null;
            if (c.Method.ReturnType != typeof(double))
                return null;
            string? fn = (c.Method.Name, ps.Length) switch
            {
                ("Sqrt", 1) => "math.sqrt",
                ("Sin", 1) => "math.sin",
                ("Cos", 1) => "math.cos",
                ("Tan", 1) => "math.tan",
                ("Exp", 1) => "math.exp",
                ("Log", 1) => "math.log",
                ("Abs", 1) => "math.abs",
                ("Pow", 2) => "^",
                _ => null,
            };
            if (fn is null)
                return null;
            if (fn == "^")
                return "(" + Emit(c.Arguments[0]) + " ^ " + Emit(c.Arguments[1]) + ")";
            return fn + "(" + Emit(c.Arguments[0]) + ")";
        }

        private string Temp() => "t" + (_temps++).ToString(CultureInfo.InvariantCulture);

        private void Line(string text) => _out.Append(_indent).Append(text).Append('\n');

        // Lowers `e` in a nested block: its statements go to a buffer of their own,
        // which the caller places under a condition.
        private string EmitNested(Expression e, out string statements)
        {
            var saved = _out;
            string savedIndent = _indent;
            _out = new StringBuilder();
            _indent = savedIndent + "  ";
            string value = Emit(e);
            statements = _out.ToString();
            _out = saved;
            _indent = savedIndent;
            return value;
        }

        private string Emit(Expression e)
        {
            switch (e.NodeType)
            {
                case ExpressionType.Parameter:
                    if (_parameters.TryGetValue((ParameterExpression)e, out var name))
                        return name;
                    throw Unsupported("a variable that is not a parameter of the lambda");
                case ExpressionType.Constant:
                    return Constant((ConstantExpression)e);
                case ExpressionType.Convert:
                case ExpressionType.ConvertChecked:
                {
                    var u = (UnaryExpression)e;
                    if (u.Method != null)
                        return Invoke(u.Method, "0", new[] { u.Operand });
                    char from = KindOf(u.Operand.Type), to = KindOf(u.Type);
                    if (from == 'o' || to == 'o')
                    {
                        // A reference conversion that cannot fail; any other (a box, an
                        // unbox, a cast that checks) is refused.
                        if (from == 'o' && to == 'o' && !u.Operand.Type.IsValueType && !u.Type.IsValueType
                            && u.Type.IsAssignableFrom(u.Operand.Type))
                            return Emit(u.Operand);
                        throw Unsupported("a conversion from " + u.Operand.Type.FullName + " to " + u.Type.FullName);
                    }
                    return Convert(Emit(u.Operand), from, to, e.NodeType == ExpressionType.ConvertChecked);
                }
                case ExpressionType.Negate:
                case ExpressionType.NegateChecked:
                case ExpressionType.UnaryPlus:
                case ExpressionType.Not:
                case ExpressionType.OnesComplement:
                    return Unary((UnaryExpression)e);
                case ExpressionType.AndAlso:
                case ExpressionType.OrElse:
                    return ShortCircuit((BinaryExpression)e);
                case ExpressionType.Conditional:
                    return Conditional((ConditionalExpression)e);
                case ExpressionType.MemberAccess:
                    return MemberAccess((MemberExpression)e);
                case ExpressionType.Call:
                {
                    var c = (MethodCallExpression)e;
                    return MathCall(c) ?? Invoke(c.Method, c.Object is null ? "0" : Emit(c.Object), c.Arguments);
                }
                case ExpressionType.New:
                {
                    var n = (NewExpression)e;
                    if (n.Constructor is null)
                        throw Unsupported("a value type's default construction");
                    var parameters = n.Constructor.GetParameters();
                    string kinds = SiteKinds(false, parameters, n.Type);
                    string args = Arguments(n.Arguments);
                    int k = Member(n.Constructor, parameters.Length);
                    return Site("new", kinds) + "(L, " + K(k) + args + ")";
                }
                case ExpressionType.Add:
                case ExpressionType.AddChecked:
                case ExpressionType.Subtract:
                case ExpressionType.SubtractChecked:
                case ExpressionType.Multiply:
                case ExpressionType.MultiplyChecked:
                case ExpressionType.Divide:
                case ExpressionType.Modulo:
                case ExpressionType.And:
                case ExpressionType.Or:
                case ExpressionType.ExclusiveOr:
                case ExpressionType.LeftShift:
                case ExpressionType.RightShift:
                case ExpressionType.Equal:
                case ExpressionType.NotEqual:
                case ExpressionType.LessThan:
                case ExpressionType.LessThanOrEqual:
                case ExpressionType.GreaterThan:
                case ExpressionType.GreaterThanOrEqual:
                    return Binary((BinaryExpression)e);
                default:
                    throw Unsupported("the " + e.NodeType + " node");
            }
        }

        private string Constant(ConstantExpression c)
        {
            object v = c.Value;
            char kind = KindOf(c.Type);
            if (kind == 'o')
            {
                if (v is null)
                    return "0";
                int k = Constants.Count;
                Constants.Add(v);
                return "__obj(L, " + K(k) + ")";
            }
            switch (kind)
            {
                case 'b':
                    return (bool)v ? "true" : "false";
                case 'i':
                    return "(" + ((int)v).ToString(CultureInfo.InvariantCulture) + ")";
                case 'l':
                    long l = (long)v;
                    return l == long.MinValue ? "math.mininteger" : "(" + l.ToString(CultureInfo.InvariantCulture) + ")";
                case 'f':
                    return Double((float)v);
                default:
                    return Double((double)v);
            }
        }

        private static string Double(double d)
        {
            if (double.IsNaN(d))
                return "(0.0/0.0)";
            if (double.IsPositiveInfinity(d))
                return "math_huge";
            if (double.IsNegativeInfinity(d))
                return "(-math_huge)";
            string s = d.ToString("R", CultureInfo.InvariantCulture);
            if (s.IndexOf('.') < 0 && s.IndexOf('E') < 0)
                s += ".0";
            return "(" + s + ")";
        }

        private static string Convert(string x, char from, char to, bool check)
        {
            if (from == to)
                return x;
            if (from == 'b' || to == 'b')
                throw Unsupported("a conversion to or from bool");
            switch (to)
            {
                case 'i':
                    if (from == 'l')
                        return check ? "ck32(" + x + ")" : "w32(" + x + ")";
                    return "trunc(" + x + ", -2147483648, 2147483647, " + (check ? "true" : "false") + ")";
                case 'l':
                    if (from == 'i')
                        return x;
                    return "trunc(" + x + ", math.mininteger, math.maxinteger, " + (check ? "true" : "false") + ")";
                case 'd':
                    return from == 'f' ? x : "(" + x + " + 0.0)";
                default: // 'f'
                    return from == 'd' ? "f32(" + x + ")" : "f32(" + x + " + 0.0)";
            }
        }

        private string Unary(UnaryExpression u)
        {
            if (u.Method != null)
                return Invoke(u.Method, "0", new[] { u.Operand });
            char k = KindOf(u.Type);
            string x = Emit(u.Operand);
            switch (u.NodeType)
            {
                case ExpressionType.UnaryPlus:
                    return x;
                case ExpressionType.Negate:
                case ExpressionType.NegateChecked:
                    bool check = u.NodeType == ExpressionType.NegateChecked;
                    return k switch
                    {
                        'i' => (check ? "ck32(-" : "w32(-") + x + ")",
                        'l' => check ? "sub64c(0, " + x + ")" : "(-" + x + ")",
                        'f' => "f32(-" + x + ")",
                        'd' => "(-" + x + ")",
                        _ => throw Unsupported("negating a " + u.Type.FullName),
                    };
                default: // Not, OnesComplement
                    if (k == 'b')
                        return "(not " + x + ")";
                    if (k is 'i' or 'l')
                        return "(~" + x + ")";
                    throw Unsupported("the complement of a " + u.Type.FullName);
            }
        }

        private string ShortCircuit(BinaryExpression b)
        {
            if (b.Method != null)
                throw Unsupported("a user-defined operator");
            string left = Emit(b.Left);
            string right = EmitNested(b.Right, out string statements);
            string op = b.NodeType == ExpressionType.AndAlso ? "and" : "or";
            if (statements.Length == 0)
                return "(" + left + " " + op + " " + right + ")";
            string t = Temp();
            Line("local " + t + " = " + left);
            Line((op == "and" ? "if " : "if not ") + t + " then");
            _out.Append(statements);
            Line("  " + t + " = " + right);
            Line("end");
            return t;
        }

        private string Conditional(ConditionalExpression c)
        {
            if (c.Type == typeof(void))
                throw Unsupported("a conditional without a value");
            KindOf(c.Type);
            string test = Emit(c.Test);
            string yes = EmitNested(c.IfTrue, out string yesStatements);
            string no = EmitNested(c.IfFalse, out string noStatements);
            string t = Temp();
            Line("local " + t);
            Line("if " + test + " then");
            _out.Append(yesStatements);
            Line("  " + t + " = " + yes);
            Line("else");
            _out.Append(noStatements);
            Line("  " + t + " = " + no);
            Line("end");
            return t;
        }

        private string Binary(BinaryExpression b)
        {
            if (b.Method != null)
            {
                if (b.IsLiftedToNull || b.IsLifted)
                    throw Unsupported("a lifted operator");
                return Invoke(b.Method, "0", new[] { b.Left, b.Right });
            }
            if (b.Conversion != null)
                throw Unsupported("a coalescing conversion");
            char k = KindOf(b.Left.Type);
            if (k == 'o')
            {
                // Reference equality; a value type's (a boxed copy) is not identity.
                if (b.NodeType is not (ExpressionType.Equal or ExpressionType.NotEqual)
                    || b.Left.Type.IsValueType || b.Right.Type.IsValueType || KindOf(b.Right.Type) != 'o')
                    throw Unsupported("the " + b.NodeType + " of two " + b.Left.Type.FullName + " values");
                string l = Emit(b.Left), r = Emit(b.Right);
                return "(" + l + (b.NodeType == ExpressionType.Equal ? " == " : " ~= ") + r + ")";
            }
            if (KindOf(b.Right.Type) != k && b.NodeType is not (ExpressionType.LeftShift or ExpressionType.RightShift))
                throw Unsupported("operands of two types");
            string x = Emit(b.Left);
            string y = Emit(b.Right);
            switch (b.NodeType)
            {
                case ExpressionType.Equal: return "(" + x + " == " + y + ")";
                case ExpressionType.NotEqual: return "(" + x + " ~= " + y + ")";
                case ExpressionType.LessThan: return Ordered(k, x, " < ", y);
                case ExpressionType.LessThanOrEqual: return Ordered(k, x, " <= ", y);
                case ExpressionType.GreaterThan: return Ordered(k, x, " > ", y);
                case ExpressionType.GreaterThanOrEqual: return Ordered(k, x, " >= ", y);
            }
            if (k == 'b')
            {
                return b.NodeType switch
                {
                    ExpressionType.And => "band(" + x + ", " + y + ")",
                    ExpressionType.Or => "bor(" + x + ", " + y + ")",
                    ExpressionType.ExclusiveOr => "(" + x + " ~= " + y + ")",
                    _ => throw Unsupported("the " + b.NodeType + " of two bools"),
                };
            }
            if (k is 'f' or 'd')
            {
                string r = b.NodeType switch
                {
                    ExpressionType.Add or ExpressionType.AddChecked => "(" + x + " + " + y + ")",
                    ExpressionType.Subtract or ExpressionType.SubtractChecked => "(" + x + " - " + y + ")",
                    ExpressionType.Multiply or ExpressionType.MultiplyChecked => "(" + x + " * " + y + ")",
                    ExpressionType.Divide => "(" + x + " / " + y + ")",
                    ExpressionType.Modulo => "fmod(" + x + ", " + y + ")",
                    _ => throw Unsupported("the " + b.NodeType + " of two floating values"),
                };
                return k == 'f' ? "f32(" + r + ")" : r;
            }
            bool i32 = k == 'i';
            string min = i32 ? "-2147483648" : "math.mininteger";
            switch (b.NodeType)
            {
                case ExpressionType.Add: return i32 ? "w32(" + x + " + " + y + ")" : "(" + x + " + " + y + ")";
                case ExpressionType.Subtract: return i32 ? "w32(" + x + " - " + y + ")" : "(" + x + " - " + y + ")";
                case ExpressionType.Multiply: return i32 ? "w32(" + x + " * " + y + ")" : "(" + x + " * " + y + ")";
                case ExpressionType.AddChecked: return i32 ? "ck32(" + x + " + " + y + ")" : "add64c(" + x + ", " + y + ")";
                case ExpressionType.SubtractChecked: return i32 ? "ck32(" + x + " - " + y + ")" : "sub64c(" + x + ", " + y + ")";
                case ExpressionType.MultiplyChecked: return i32 ? "ck32(" + x + " * " + y + ")" : "mul64c(" + x + ", " + y + ")";
                case ExpressionType.Divide: return "idiv(" + x + ", " + y + ", " + min + ")";
                case ExpressionType.Modulo: return "irem(" + x + ", " + y + ", " + min + ")";
                case ExpressionType.And: return "(" + x + " & " + y + ")";
                case ExpressionType.Or: return "(" + x + " | " + y + ")";
                case ExpressionType.ExclusiveOr: return "(" + x + " ~ " + y + ")";
                case ExpressionType.LeftShift:
                    return i32 ? "w32(" + x + " << (" + y + " & 31))" : "(" + x + " << (" + y + " & 63))";
                case ExpressionType.RightShift:
                    return "sar(" + x + ", " + y + (i32 ? " & 31)" : " & 63)");
            }
            throw Unsupported("the " + b.NodeType + " node");
        }

        private static string Ordered(char k, string x, string op, string y)
        {
            if (k is 'b' or 'o')
                throw Unsupported("ordering two bools");
            return "(" + x + op + y + ")";
        }
    }
}
