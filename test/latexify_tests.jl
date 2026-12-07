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

# The collected closure of μ₁₃ is a sum of two fractions. The ordering of terms in the numerator
# can vary across Symbolics versions, so all four variants are accepted.
frac1 = (raw"\frac{3 \mu_{1 1} \mu_{1 2}}{\mu_{1 0}}", raw"\frac{3 \mu_{1 2} \mu_{1 1}}{\mu_{1 0}}")
frac2 = raw"\frac{2 \mu_{1 1}^{3}}{\mu_{1 0}^{2}}"
μ13 = vcat([f * " - " * frac2 for f in frac1], [" - " * frac2 * " + " * f for f in frac1])
expected = [
    raw"\begin{align*}" * "\n" * raw"\mu_{1 2} &= \frac{\mu_{1 1}^{2}}{\mu_{1 0}} " * "\\\\\n" *
        raw"\mu_{1 3} &= " * s * "\n" * raw"\end{align*}" * "\n" for s in μ13
]
exprl = latexify(closed_raw_eqs, :closure)
@test String(exprl) in expected

@test_throws MethodError latexify(raw_eqs, :closure)

# Signs are moved out of fractions and sums for display
tidy_latex(ex) = String(latexify(MomentClosure.tidy_signs(ex); env = :raw, mult_symbol = ""))
signs = [
    :(a + (-b) / c) => raw"a - \frac{b}{c}",
    :(a + b / (-c)) => raw"a - \frac{b}{c}",
    :(a + (-b) / (-c)) => raw"a + \frac{b}{c}",
    :(a + b * (-c)) => "a - b c",
    :(a + (-b) * (-c)) => "a + b c",
    :(a + (-b - c) * x) => raw"a - \left( b + c \right) x",
    :(a + (-b - c) * (-d - e)) => raw"a + \left( b + c \right) \left( d + e \right)",
    :(a + -2 * (b + c) * x) => raw"a - 2 \left( b + c \right) x",
    :(a + (-1 // 2) * x) => raw"a - \frac{1}{2} x",
    :(a + (b - c) * x) => raw"a + \left( b - c \right) x", # mixed signs stay
    :(a + exp(-x)) => raw"a + e^{ - x}",                  # no signs through functions
]
for (ex, expected) in signs
    @test tidy_latex(ex) == expected
    @test MomentClosure.tidy_signs(MomentClosure.tidy_signs(ex)) == MomentClosure.tidy_signs(ex)
end

# Check that decimal numbers and time dependence are correctly formatted in the moment equations.
rn_decimals = @reaction_network begin
    0.05, X --> 0
    10.05 * (1 + sin(t)), 0 --> X
    2.0 * k, 2X --> 0
    1, Y --> 0
end
eqs_decimals = generate_raw_moment_eqs(rn_decimals, 2)
dμ₁ = MomentClosure.format_moment_eqs(eqs_decimals)[1]
@test occursin("(-0.05 + 2k)*μ₁₀", dμ₁)
@test occursin("10.05", dμ₁)
@test occursin("sin(t)", dμ₁)
@test occursin("2k", dμ₁)
@test !occursin("2.0", dμ₁)
@test !occursin(r"μ[₀-₉]+\(t\)", dμ₁)
# the right-hand side -μ₀₁ cancels the left-hand side variable if they are added
@test MomentClosure.format_moment_eqs(eqs_decimals)[2] == "dμ₀₁/dt = -μ₀₁"
closure_decimals = MomentClosure.format_closure(moment_closure(eqs_decimals, "normal"))
@test !any(occursin(r"μ[₀-₉]+\(t\)", c) for c in closure_decimals)

# a non-default time variable τ
rn_τ = @reaction_network begin
    @ivs τ
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p * g, 0 --> P
    γ_p, P --> 0
end
closed_τ = moment_closure(generate_raw_moment_eqs(rn_τ, 2), "normal")
eqs_τ = MomentClosure.format_moment_eqs(closed_τ)
@test startswith(eqs_τ[1], "dμ₁₀/dτ = ")
@test !any(occursin("(τ)", s) for s in vcat(eqs_τ, MomentClosure.format_closure(closed_τ)))
latex_τ = string(latexify(closed_τ))
@test occursin("d\\tau", latex_τ) && !occursin("\\left( \\tau \\right)", latex_τ)
