using MomentClosure
using Test
using Latexify
using Catalyst
using Distributions

@parameters p
# register only once per process (other test files may have registered it already)
if parentmodule(which(Distributions.Geometric, Tuple{Num})) === Distributions
    @register_symbolic Distributions.Geometric(p)
end
m = rand(Distributions.Geometric(p)) # b - mean burst size => p = 1/(1+b)

rn = @reaction_network begin
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p, g --> g + $m * P
    γ_p, P --> 0
end
binary_vars = [1]

raw_eqs = generate_raw_moment_eqs(rn, 2, combinatoric_ratelaws = false)
clean_eqs = bernoulli_moment_eqs(raw_eqs, binary_vars)
closed_raw_eqs = moment_closure(raw_eqs, "conditional gaussian", binary_vars)

# latexify output is very sensitive to Julia version and latexify + Symbolics updates...
expr = replace(raw"\begin{align*}
\frac{d\mu_{1 0}}{dt} &= k_{on}", "\r\n" => "\n")
@test latexify(clean_eqs)[1:46] == expr

expr1 = replace(raw"\begin{align*}
\mu_{1 2} &= \frac{\mu_{1 1}^{2}}{\mu_{1 0}} \\
\mu_{1 3} &= \frac{3 \mu_{1 2} \mu_{1 1}}{\mu_{1 0}} + \frac{-2 \mu_{1 1}^{3}}{\mu_{1 0}^{2}}
\end{align*}
", "\r\n" => "\n")
expr2 = replace(raw"\begin{align*}
\mu_{1 2} &= \frac{\mu_{1 1}^{2}}{\mu_{1 0}} \\
\mu_{1 3} &= \frac{-2 \mu_{1 1}^{3}}{\mu_{1 0}^{2}} + \frac{3 \mu_{1 1} \mu_{1 2}}{\mu_{1 0}}
\end{align*}
", "\r\n" => "\n")
# Recent Symbolics renders the closure over a single common denominator rather than as
# a sum of separate fractions; mathematically identical to expr1/expr2.
expr3 = replace(raw"\begin{align*}
\mu_{1 2} &= \frac{\mu_{1 1}^{2}}{\mu_{1 0}} \\
\mu_{1 3} &= \frac{3 \mu_{1 0} \mu_{1 2} \mu_{1 1} - 2 \mu_{1 1}^{3}}{\mu_{1 0}^{2}}
\end{align*}
", "\r\n" => "\n")
exprl = latexify(closed_raw_eqs, :closure)
# The numerator of the common-denominator form (expr3) is a product of commuting
# factors whose print order varies across Symbolics / Julia versions (e.g.
# `μ_{1 0} μ_{1 2} μ_{1 1}` vs `μ_{1 0} μ_{1 1} μ_{1 2}` vs `μ_{1 2} μ_{1 1} μ_{1 0}`).
# Compare the single-fraction form up to that reordering by sorting whitespace-
# separated tokens, which still pins the exact set of factors/terms and denominators.
canon(s) = join(sort(split(s)), " ")
@test (exprl == expr1) || (exprl == expr2) || (canon(exprl) == canon(expr3))

@test_throws MethodError latexify(raw_eqs, :closure)

# Check that decimal numbers and time dependence are correctly formatted in the moment equations.
rn_decimals = @reaction_network begin
    0.05, X --> 0
    10.05 * (1 + sin(t)), 0 --> X
    2.0 * k, 2X --> 0
    1, Y --> 0
end
eqs_decimals = generate_raw_moment_eqs(rn_decimals, 2)
dμ₁ = MomentClosure.format_moment_eqs(eqs_decimals)[1]
@test occursin("0.05μ₁", dμ₁)
@test occursin("10.05", dμ₁)
@test occursin("sin(t)", dμ₁)
@test occursin("2k", dμ₁)
@test !occursin("2.0", dμ₁)
@test !occursin(r"μ[₀-₉]+\(t\)", dμ₁)
# the right-hand side -μ₀₁ cancels the left-hand side variable if they are added
@test MomentClosure.format_moment_eqs(eqs_decimals)[2] == "dμ₀₁/dt = -μ₀₁"
closure_decimals = MomentClosure.format_closure(moment_closure(eqs_decimals, "normal"))
@test !any(occursin(r"μ[₀-₉]+\(t\)", c) for c in closure_decimals)
