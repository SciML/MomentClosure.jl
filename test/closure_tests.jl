using MomentClosure
using MomentClosure: define_M, define_μ
using Symbolics: value, expand, substitute, get_variables
using SymbolicUtils: Fixpoint
using Test
using Catalyst
using ModelingToolkitBase: get_eqs

# Recent Symbolics keeps expressions such as `x^-1` and `(1 / x)` in distinct (but
# mathematically equal) forms, so `isequal`/`simplify` no longer reliably proves two
# closure expressions equal. Check equality by evaluating the difference at a generic
# point instead; identically-zero rational functions vanish at any non-singular point.
function symeq(expr1, expr2; atol = 1.0e-10)
    diff = expr1 - expr2
    vars = get_variables(diff)
    point = Dict(v => 1.0 + i / 17 for (i, v) in enumerate(vars))
    return isapprox(Float64(value(substitute(diff, point))), 0; atol = atol)
end

rn = @reaction_network begin
    (c₁ / Ω^2), 2X + Y → 3X
    (c₂), X → Y
    (Ω * c₃, c₄), 0 ↔ X
end

@syms c₁::Real c₂::Real c₃::Real c₄::Real Ω::Real
μ = define_μ(2, 4, default_t())
M = define_M(2, 4, default_t())

# --- Test closures on central moment equations ---

sys = generate_central_moment_eqs(rn, 2, 4, combinatoric_ratelaws = false)
expr1 = get_eqs(sys)[1].rhs
closed_eqs = moment_closure(sys, "zero")
@test get_closure(closed_eqs) isa MomentClosure.OrderedDict
@test get_closure(closed_eqs)[M[2, 2]] == 0
expr1 = get_eqs(closed_eqs)[1].rhs
expr2 = c₃ * Ω + M[1, 1] * c₁ * μ[1, 0] * (Ω^-2) + M[1, 1] * c₁ * (Ω^-2) * (μ[1, 0] - 1) + c₁ * M[2, 0] * μ[0, 1] * (Ω^-2) +
    c₁ * μ[0, 1] * μ[1, 0] * (Ω^-2) * (μ[1, 0] - 1) - c₂ * μ[1, 0] - c₄ * μ[1, 0]
@test isequal(simplify(expr1), simplify(expr2))

# check that deterministic_IC is working with central moments
ic_values = Dict(deterministic_IC([2, 5], closed_eqs))
@test length(ic_values) == 5
@test ic_values[μ[1, 0]] == 2 && ic_values[μ[0, 1]] == 5 && ic_values[M[1, 1]] == 0

closed_eqs = moment_closure(sys, "normal")
@test isequal(get_closure(closed_eqs)[M[0, 4]], 3 * M[0, 2]^2)

closed_eqs = moment_closure(sys, "log-normal")
expr1 = get_closure(closed_eqs)[M[1, 2]]
expr2 = μ[1, 0] * μ[0, 1]^2 * (1.0 + M[0, 2] * μ[0, 1]^-2) * (1.0 + M[1, 1] * (μ[0, 1]^-1) * (μ[1, 0]^-1))^2 -
    M[0, 2] * μ[1, 0] - μ[1, 0] * μ[0, 1]^2 - 2 * M[1, 1] * μ[0, 1]
@test symeq(expr1, expr2)

closed_eqs = moment_closure(sys, "poisson")
@test isequal(get_closure(closed_eqs)[M[3, 0]], μ[1, 0])

closed_eqs = moment_closure(sys, "gamma")
expr1 = get_closure(closed_eqs)[M[2, 1]]
expr2 = M[2, 0] * μ[0, 1] + μ[0, 1] * μ[1, 0]^2 + 2 * M[1, 1] * μ[1, 0] + 2 * M[1, 1] * M[2, 0] * μ[1, 0]^-1 -
    M[2, 0] * μ[0, 1] - μ[0, 1] * μ[1, 0]^2 - 2 * M[1, 1] * μ[1, 0]
@test symeq(expr1, expr2)

closed_eqs = moment_closure(sys, "derivative matching")
expr1 = get_closure(closed_eqs)[sys.M[0, 4]]
expr2 = μ[0, 1]^4 * (M[0, 2] + μ[0, 1]^2)^-6 * (M[0, 3] + μ[0, 1]^3 + 3 * M[0, 2] * μ[0, 1])^4 - μ[0, 1]^4 -
    6 * M[0, 2] * μ[0, 1]^2 - 4 * M[0, 3] * μ[0, 1]
@test isequal(simplify(expr1), simplify(expr2))

# --- Test closures on raw moment equations ---

sys = generate_raw_moment_eqs(rn, 2, combinatoric_ratelaws = false)
closed_eqs = moment_closure(sys, "zero")
expr1 = get_closure(closed_eqs)[μ[3, 0]]
expr2 = -2 * μ[1, 0]^3 + 3 * μ[1, 0] * μ[2, 0]
@test isequal(expr1, expr2)

closed_eqs = moment_closure(sys, "normal")
expr1 = get_closure(closed_eqs)[sys.μ[1, 2]]
expr2 = 2 * μ[0, 1] * μ[1, 1] + μ[0, 2] * μ[1, 0] - 2 * μ[1, 0] * μ[0, 1]^2
@test isequal(expr1, expr2)
expr1 = get_eqs(closed_eqs)[5].rhs
expr2 = c₂ * μ[1, 0] + 2 * c₂ * μ[1, 1] + c₁ * μ[0, 1] * μ[2, 0] * Ω^-2 - c₁ * μ[1, 1] * Ω^-2 - 4 * c₁ * μ[1, 1]^2 * Ω^-2 + 4 * c₁ * μ[0, 1] * μ[1, 1] * Ω^-2 -
    2 * c₁ * μ[0, 1] * μ[1, 0]^2 * Ω^-2 + 2 * c₁ * μ[0, 2] * μ[1, 0] * Ω^-2 - 2 * c₁ * μ[0, 2] * μ[2, 0] * Ω^-2 + 2 * c₁ * μ[1, 0] * μ[1, 1] * Ω^-2 -
    4 * c₁ * μ[1, 0] * μ[0, 1]^2 * Ω^-2 + 4 * c₁ * μ[0, 1]^2 * μ[1, 0]^2 * Ω^-2
@test isequal(simplify(expr1), simplify(expr2))

# check that deterministic_IC is working with raw moments
ic_values = Dict(deterministic_IC([2, 5], closed_eqs))
@test length(ic_values) == 5
@test ic_values[μ[1, 0]] == 2 && ic_values[μ[0, 1]] == 5 && ic_values[μ[1, 1]] == 10

closed_eqs = moment_closure(sys, "log-normal")
expr1 = get_closure(closed_eqs)[μ[1, 3]]
expr2 = μ[0, 1]^-6 * μ[0, 2]^3 * μ[1, 0]^-2 * μ[1, 1]^3
@test symeq(expr1, expr2)

closed_eqs = moment_closure(sys, "poisson")
expr1 = get_closure(closed_eqs)[μ[4, 0]]
expr2 = μ[1, 0] + 6 * μ[1, 0]^4 + 3 * μ[2, 0]^2 + 4 * μ[1, 0] * μ[3, 0] - 12 * μ[2, 0] * μ[1, 0]^2
@test isequal(expr1, expr2)

closed_eqs = moment_closure(sys, "gamma")
expr1 = get_closure(closed_eqs)[μ[0, 3]]
expr2 = μ[0, 1]^3 + 3 * μ[0, 1] * (μ[0, 2] - μ[0, 1]^2) + 2 * μ[0, 1]^-1 * (μ[0, 2] - μ[0, 1]^2)^2
@test isequal(simplify(expr1), simplify(expr2))

closed_eqs = moment_closure(sys, "derivative matching")
expr1 = get_closure(closed_eqs)[sys.μ[0, 3]]
expr2 = μ[0, 1]^-3 * μ[0, 2]^3
@test symeq(expr1, expr2)

# a network with a non-default time variable τ
rn = @reaction_network begin
    @ivs τ
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p * g, 0 --> P
    γ_p, P --> 0
end
@unpack τ = rn

only_τ(exprs) = all(union(get_variables.(exprs)...)) do v
    !Symbolics.iscall(v) || all(isequal(τ), Symbolics.arguments(v))
end

rhs_and_closure(sys) = vcat(
    [eq.rhs for eq in get_eqs(sys)],
    sys isa MomentClosure.ClosedMomentEquations ? collect(values(get_closure(sys))) : []
)

@test only_τ(rhs_and_closure(moment_closure(generate_raw_moment_eqs(rn, 2), "zero")))
@test only_τ(rhs_and_closure(bernoulli_moment_eqs(generate_central_moment_eqs(rn, 2), [1])))
@test only_τ(rhs_and_closure(moment_closure(generate_central_moment_eqs(rn, 2), "normal", [1])))

# log-normal and gamma closures need m_order ≥ 2
rn_dimer = @reaction_network begin
    k, 2X --> 0
end

rn_linear = @reaction_network begin
    k, X --> 0
end

for closure in ("log-normal", "gamma"), generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    @test_throws ArgumentError moment_closure(generate(rn_dimer, 1), closure)
    @test moment_closure(generate(rn_linear, 1), closure) isa MomentClosure.ClosedMomentEquations
end

# any string type names the closure
@test moment_closure(generate_raw_moment_eqs(rn_dimer, 2), split("zero closure")[1]) isa MomentClosure.ClosedMomentEquations

# ensure correct relabeling in permuted closures
rn_xy = @reaction_network begin
    k1, 0 --> X
    k2, 0 --> Y
    k3, X + 2Y --> 0
end
dm_closure = get_closure(moment_closure(generate_central_moment_eqs(rn_xy, 2), "derivative matching"))
@test !any(isequal(value(M[0, 3])), get_variables(dm_closure[M[4, 0]]))
