using System;
using System.Linq.Expressions;

namespace ExpressionCompileSubset
{
    internal sealed class Point
    {
        public double X;
        public double Y { get; set; }
        public Point(double x, double y) { X = x; Y = y; }
        public double Dot(Point o) => X * o.X + Y * o.Y;
        public string Name = "p";
        public static readonly Point Origin = new Point(0.5, 0);
    }

    // Expression.Compile through Dn2Cpp.Runtime.ExpressionCompiler: the tree is lowered
    // to nfcast (a Lua subset) and run by the vendored interpreter, members of .NET
    // objects reached through reflection rows. Every line matches real .NET, so a line
    // that stops matching is a regression, not a boundary that moved: wrapping int
    // arithmetic, DivideByZeroException, checked OverflowException, truncating
    // conversions, float rounding, NullReferenceException on a null target, string ==
    // through op_Equality (found by the Equal factory's reflection), static fields,
    // constructors, captured locals, hand-built trees and LambdaExpression.Compile.
    internal static class Program
    {
        // Each case builds its tree inside the guarded call: building a tree that
        // names a member is itself a reflection step.
        private static void Show<T>(string label, Func<T> run)
        {
            try { Console.WriteLine(label + ": " + run()); }
            catch (Exception e) { Console.WriteLine(label + ": " + e.GetType().Name); }
        }

        internal static int Calls;
        public static int Tick(int x) { Calls++; if (x == 4000) throw new InvalidOperationException("tick"); return x & 7; }
        public static double Half(double x) { Calls++; return x / 2; }

        // Hot lambdas that call members, and a hot member read that meets a null
        // target. Each member call happens once (Calls), also under nfcast's tier
        // (NFCAST_TIER=1), where the lambdas run as native code that calls the
        // members and a run abandoned half way is redone with the record of the
        // calls it made.
        private static string Hot()
        {
            Expression<Func<int, int>> e = i => Tick(i) * 3 + Tick(i + 1);
            var f = e.Compile();
            long sum = 0;
            Calls = 0;
            string thrown = "none";
            for (int i = 0; i < 6000; i++)
            {
                try { sum += f(i); }
                catch (InvalidOperationException x) { thrown = x.Message + "@" + i; }
            }
            Expression<Func<Point, int, double>> g = (p, i) => p.X * i + p.Dot(p) + Half(i);
            var h = g.Compile();
            var pt = new Point(1.5, 2);
            double acc = 0;
            for (int i = 0; i < 6000; i++) acc += h(pt, i);
            Expression<Func<Point, double>> n = p => p.X;
            var nf = n.Compile();
            string nre = "none";
            for (int i = 0; i < 3000; i++)
            {
                try { acc += nf(i == 2500 ? null : pt); }
                catch (NullReferenceException) { nre = "nre@" + i; }
            }
            return sum + " " + thrown + " " + acc + " " + nre + " calls=" + Calls;
        }

        private static int Collatz()
        {
            Expression<Func<int, int>> sel = n => n % 2 == 0 ? n / 2 : 3 * n + 1;
            var f = sel.Compile();
            int steps = 0;
            for (int n = 27; n != 1; n = f(n)) steps++;
            return steps;
        }

        internal static void Run()
        {
            // numeric lambdas
            Show("inc", () => { Expression<Func<int, int>> e = x => x * 2 + 1; return e.Compile()(20); });
            Show("hyp", () => { Expression<Func<double, double, double>> e = (a, b) => Math.Sqrt(a * a + b * b); return e.Compile()(3, 4); });
            Show("lt", () => { Expression<Func<long, long, bool>> e = (a, b) => a < b && b - a > 2; return e.Compile()(1, 9); });
            Show("collatz", Collatz);
            Show("conv", () => { Expression<Func<int, double>> e = n => (double)n / 4; return e.Compile()(10); });
            Show("wrap", () => { Expression<Func<int, int, int>> e = (a, b) => a * b - a / b + a % b; return e.Compile()(int.MaxValue, -7); });
            Show("neg", () => { Expression<Func<int, int, int>> e = (a, b) => a / b + a % b; return e.Compile()(-7, 2); });
            Show("div0", () => { Expression<Func<int, int, int>> e = (a, b) => a / b; return e.Compile()(1, 0); });
            Show("trunc", () => { Expression<Func<double, int>> e = d => (int)d; return e.Compile()(-2.75); });
            Show("single", () => { Expression<Func<float, float, float>> e = (a, b) => a / b; return e.Compile()(1f, 3f); });
            Show("checked", () => { Expression<Func<int, int>> e = a => checked(a + 1); return e.Compile()(int.MaxValue); });
            Show("shift", () => { Expression<Func<long, int, long>> e = (a, n) => (a >> n) ^ (a << n); return e.Compile()(-1000, 3); });
            int k = 7;
            Show("cap", () => { Expression<Func<int, int>> e = x => x + k; return e.Compile()(5); });

            // object access
            Show("len2", () => { Expression<Func<Point, double>> e = p => p.X * p.X + p.Y * p.Y; return e.Compile()(new Point(3, 4)); });
            Show("dot", () => { Expression<Func<Point, Point, double>> e = (p, q) => p.Dot(q); return e.Compile()(new Point(1, 2), new Point(3, 4)); });
            Show("nameLen", () => { Expression<Func<Point, int>> e = p => p.Name.Length; return e.Compile()(new Point(0, 0)); });
            Show("sw", () => { Expression<Func<string, string, bool>> e = (s, t) => s.StartsWith(t); return e.Compile()("expression", "exp"); });
            Show("nullref", () => { Expression<Func<Point, double>> e = p => p.X; return e.Compile()(null); });
            Show("streq", () => { Expression<Func<string, string, bool>> e = (s, t) => s == t; return e.Compile()("ab", "a" + "b".ToString()); });
            Show("static", () => { Expression<Func<double>> e = () => Point.Origin.X + 1; return e.Compile()(); });
            Show("pick", () => { Expression<Func<Point, Point, Point>> e = (p, q) => p.X > q.X ? p : q; return e.Compile()(new Point(1, 2), new Point(3, 4)).Y; });
            Show("isnull", () => { Expression<Func<Point, bool>> e = p => p == null || p.Name == null; return e.Compile()(null); });
            Show("mk", () => { Expression<Func<double, Point>> e = d => new Point(d, d + 1); return e.Compile()(2).Y; });
            Show("hot", Hot);

            // hand-built tree
            Show("built", () =>
            {
                var px = Expression.Parameter(typeof(int), "x");
                var body = Expression.Multiply(Expression.Add(px, Expression.Constant(3)), px);
                return Expression.Lambda<Func<int, int>>(body, px).Compile()(4);
            });
            Show("lambda", () =>
            {
                var px = Expression.Parameter(typeof(double), "x");
                LambdaExpression l = Expression.Lambda<Func<double, double>>(Expression.Condition(Expression.GreaterThan(px, Expression.Constant(0.0)), px, Expression.Negate(px)), px);
                return ((Func<double, double>)l.Compile())(-2.5);
            });
        }
    }
}
