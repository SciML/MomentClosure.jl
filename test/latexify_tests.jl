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

@test startswith(latexify(clean_eqs), "\\begin{align*}\n\\frac{d\\langle g \\rangle}{dt} &= k_{on}")
@test startswith(latexify(clean_eqs; notation = "multi-index"), "\\begin{align*}\n\\frac{d\\mu_{1 0}}{dt} &= k_{on}")

closure_latex = String(latexify(closed_raw_eqs, :closure))
@test occursin(raw"\langle g P^{2} \rangle &= \frac{\langle g P \rangle^{2}}{\langle g \rangle}", closure_latex)
closure_latex = String(latexify(closed_raw_eqs, :closure; notation = "multi-index"))
@test occursin(raw"\mu_{1 2} &= \frac{\mu_{1 1}^{2}}{\mu_{1 0}}", closure_latex)
@test !occursin("n_{1}", closure_latex)
# the multi-indices are defined in the last line if requested
closure_latex = String(latexify(closed_raw_eqs, :closure; notation = "multi-index", definitions = true))
@test endswith(closure_latex, raw"\mu_{n_{1} n_{2}} &= \langle g^{n_{1}} P^{n_{2}} \rangle" * "\n" * raw"\end{align*}" * "\n")

@test_throws MethodError latexify(raw_eqs, :closure)
@test_throws ArgumentError latexify(raw_eqs; notation = "tuples")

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
@test occursin("(-0.05 + 2k)*⟨X⟩", dμ₁)
@test occursin("10.05", dμ₁)
@test occursin("sin(t)", dμ₁)
@test occursin("2k", dμ₁)
@test !occursin("2.0", dμ₁)
@test !occursin(r"μ[₀-₉]+\(t\)", MomentClosure.format_moment_eqs(eqs_decimals; notation = "multi-index")[1])
# the right-hand side -⟨Y⟩ cancels the left-hand side variable if they are added
@test MomentClosure.format_moment_eqs(eqs_decimals)[2] == "d⟨Y⟩/dt = -⟨Y⟩"
@test MomentClosure.format_moment_eqs(eqs_decimals; notation = "multi-index")[2] == "dμ₀₁/dt = -μ₀₁"
closure_decimals = MomentClosure.format_closure(moment_closure(eqs_decimals, "normal"))
@test "⟨X²Y⟩ = ⟨Y⟩*⟨X²⟩ + 2⟨X⟩*⟨XY⟩ - 2⟨Y⟩*(⟨X⟩^2)" in closure_decimals

# a non-default time variable τ
rn_τ = @reaction_network begin
    @ivs τ
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p * g * (1 + sin(τ)), 0 --> P
    γ_p, P --> 0
end
closed_τ = moment_closure(generate_raw_moment_eqs(rn_τ, 2), "normal")
eqs_τ = MomentClosure.format_moment_eqs(closed_τ)
@test startswith(eqs_τ[1], "d⟨g⟩/dτ = ")
multiindex_τ = vcat(MomentClosure.format_moment_eqs(closed_τ; notation = "multi-index"), MomentClosure.format_closure(closed_τ; notation = "multi-index"))
@test !any(occursin(r"[μM][₀-₉_]+\(τ\)", s) for s in multiindex_τ)
# only the time-dependent rate keeps its argument τ
latex_τ = string(latexify(closed_τ))
@test occursin(raw"\frac{d\langle g P \rangle}{d\tau}", latex_τ)
@test count(raw"\left( \tau \right)", latex_τ) == count(raw"\sin\left( \tau \right)", latex_τ) > 0

# displays of moments whose indices would collide without separators
displays = [
    ((1, 10), :raw, "multi-index", true) => raw"\mu_{(1,10)}",
    ((11, 0), :raw, "multi-index", true) => raw"\mu_{(11,0)}",
    ((1, 10), :central, "multi-index", true) => "M_{(1,10)}",
    ((11, 0), :central, "multi-index", true) => "M_{(11,0)}",
    ((1, 10), :raw, "species", true) => raw"\langle X Y^{10} \rangle",
    ((11, 0), :raw, "species", true) => raw"\langle X^{11} \rangle",
    ((1, 10), :central, "species", true) => "M_{X,Y^{10}}",
    ((11, 0), :central, "species", true) => "M_{X^{11}}",
    ((1, 10), :raw, "species", false) => "⟨XY¹⁰⟩",
    ((11, 0), :raw, "species", false) => "⟨X¹¹⟩",
    ((1, 10), :central, "species", false) => "M[X, Y¹⁰]",
    ((11, 0), :central, "species", false) => "M[X¹¹]",
]
for ((i, moment_type, notation, latex), expected) in displays
    @test MomentClosure.moment_display(i, moment_type, ["X", "Y"], notation, latex; tuples = true, separate = false) == expected
end

# species A and B are distinguished from AB, and the definitions of the moment symbols give the full species order
rn_AB = @reaction_network begin
    k, A + B --> AB
    d, AB --> A + B
end
latex_AB = String(latexify(generate_raw_moment_eqs(rn_AB, 2)))
@test occursin(raw"\langle A \cdot B \rangle", latex_AB) && occursin(raw"\langle AB \rangle", latex_AB)
latex_AB = String(latexify(generate_raw_moment_eqs(rn_AB, 2); notation = "multi-index", definitions = true))
@test occursin(raw"\mu_{n_{1} n_{2} n_{3}} &= \langle A^{n_{1}} \cdot B^{n_{2}} \cdot AB^{n_{3}} \rangle", latex_AB)
latex_AB = String(latexify(generate_central_moment_eqs(rn_AB, 2); definitions = true))
@test occursin(raw"M_{A^{n_{1}},B^{n_{2}},AB^{n_{3}}} &= ", latex_AB)

# individual moments (given by a monomial or an index)
X, Y = species(rn_decimals)
closed_XY = moment_closure(eqs_decimals, "normal")
moments_latex = String(latexify(closed_XY, [X^2 * Y, X]))
@test moments_latex == String(latexify(closed_XY, [(2, 1), (1, 0)]))
@test occursin(raw"\langle X^{2} Y \rangle &= \langle Y \rangle \langle X^{2} \rangle", moments_latex) # closure
@test occursin(raw"\langle X \rangle &= \mu_{1 0}", moments_latex) # a variable is shown with its name
@test occursin(raw"M_{X^{2}} &= \langle X^{2} \rangle - \langle X \rangle^{2}", String(latexify(closed_XY, X^2; moment_type = :central)))
# the moment type follows the moment equations by default
@test occursin(raw"M_{X^{2}} &= M_{2 0}", String(latexify(generate_central_moment_eqs(rn_decimals, 2), X^2)))
@test_throws ArgumentError latexify(closed_XY, (2,))
