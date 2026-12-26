using MomentClosure
using MomentClosure: expected_coeff, expand_mod
using Symbolics: value, simplify, expand, substitute
import Distributions: Bernoulli, Geometric
using Catalyst
using Test
using ModelingToolkitBase: t_nounits as t, D_nounits as D
using ModelingToolkitBase: get_eqs, get_iv, get_ps, unknowns

# --- check that expected values of stoichiometric coefficients are computed correctly ---

@parameters b, d, p
b = value(b); d = value(d); p = value(p)
@test isequal(expected_coeff(2, 3), 8)
@test isequal(expected_coeff(b, 2), b^2)
@test isequal(expected_coeff(b * d, 2), b^2 * d^2)
@test isequal(expected_coeff(b / d, 2), b^2 / d^2)
@test isequal(expected_coeff(b + 1, 2), b^2 + 2b + 1)
@test isequal(expected_coeff(sin(b), 2), sin(b)^2)
# register only once per process (other test files may have registered it already)
if parentmodule(which(Geometric, Tuple{Num})) === parentmodule(Geometric)
    @register_symbolic Geometric(p)
end
m = rand(Geometric(p))
@test isequal(expand_mod(expected_coeff(m, 1)), p^-1 - 1)
@test isequal(expand_mod(expected_coeff(m, 3)), expand(-1 + 7 / p - 12 / p^2 + 6 / p^3))
# compare with the series ⟨mⁿ⟩ = Σₓ xⁿ (1 - p)ˣ p at p = 1/2, including orders beyond Int range
for n in 1:25
    series = sum(big(x)^n / big(2)^(x + 1) for x in 0:1000)
    @test value(substitute(expected_coeff(m, n), Dict(p => big(1) // 2))) ≈ series
end
if parentmodule(which(Bernoulli, Tuple{Num})) === parentmodule(Bernoulli)
    @register_symbolic Bernoulli(p)
end
@test_throws ArgumentError expected_coeff(rand(Bernoulli(p)), 1)
@test isequal(expected_coeff(m - 1, 0), 1)

# --- check random stoichiometry ---

rn = @reaction_network begin
    k_p, 0 --> $m * P
    γ_p, P --> 0
end
sys_raw = generate_raw_moment_eqs(rn, 2)
sys_central = generate_central_moment_eqs(rn, 2)
@test !occursin("rand", string(get_eqs(sys_central)))
@test isequal(get_eqs(sys_central)[1].rhs, get_eqs(sys_raw)[1].rhs)

# the CLE should give the same first two moments as the CME
for (sys, gen) in ((sys_raw, generate_raw_moment_eqs), (sys_central, generate_central_moment_eqs))
    sys_cle = gen(rn, 2; langevin = true)
    @test all(iszero(value(simplify(e1.rhs - e2.rhs; expand = true))) for (e1, e2) in zip(get_eqs(sys_cle), get_eqs(sys)))
end

# a random coefficient inside a net stoichiometry (P → m*P + Y gives m - 1 for P);
rn = @reaction_network begin
    k_p, P --> $(Num(m)) * P + Y
    γ_p, P --> 0
end
@test length(get_eqs(generate_raw_moment_eqs(rn, 2))) == 5
@test length(get_eqs(generate_central_moment_eqs(rn, 2))) == 5

# random stoichiometry is only supported for products
rn = @reaction_network begin
    k_p, $m * P --> 0
end
@test_throws ArgumentError generate_raw_moment_eqs(rn, 2)
@test_throws ArgumentError generate_central_moment_eqs(rn, 2, 3)

# --- check that moment equations are generated correctly ---

@parameters c₁, c₂, c₃, c₄, Ω

rn = @reaction_network begin
    (c₁ * Ω^-2), 2X + Y → 3X
    (c₂), X → Y
    (Ω * c₃, c₄), 0 ↔ X
end

sys = generate_central_moment_eqs(rn, 2, 4, combinatoric_ratelaws = false)
expr1 = get_eqs(sys)[2].rhs
@test isequal(D(sys.μ[1, 0]), get_eqs(sys)[1].lhs)
μ = sys.μ
M = sys.M
# simplify(value()) is needed due to diffs between ModelingToolkit Num type and SymbolicUtils types
expr2 = c₂ * μ[1, 0] + c₁ * M[1, 1] * (Ω^-2) + c₁ * μ[0, 1] * μ[1, 0] * Ω^-2 - c₁ * M[2, 1] * Ω^-2 -
    2 * c₁ * M[1, 1] * μ[1, 0] * Ω^-2 - c₁ * M[2, 0] * μ[0, 1] * Ω^-2 - c₁ * μ[0, 1] * Ω^-2 * μ[1, 0]^2
expr2 = simplify(value.(expr2))
@test isequal(simplify(expr1), expr2)

@test isequal(get_eqs(generate_central_moment_eqs(rn, 2, combinatoric_ratelaws = false)), get_eqs(sys))

sys = generate_raw_moment_eqs(rn, 2, combinatoric_ratelaws = false)
μ = sys.μ
expr1 = get_eqs(sys)[4].rhs
expr2 = c₂ * μ[2, 0] + c₁ * μ[1, 1] * Ω^-2 - c₁ * μ[3, 1] * Ω^-2 - c₂ * (μ[1, 0] + μ[1, 1]) +
    c₃ * μ[0, 1] * Ω - c₄ * μ[1, 1] - c₁ * μ[1, 2] * Ω^-2 + c₁ * μ[2, 2] * Ω^-2
expr2 = simplify(value.(expr2))
@test isequal(simplify(expr1), expr2)

# test getters
@test isequal(speciesmap(rn), speciesmap(sys))
@test isequal(get_iv(sys), t)
@test get_ps(sys) isa Vector{<:Symbolics.BasicSymbolic}

# the unknowns of open moment equations are the moments up to m_order
@test sys.q_order > sys.m_order
@test isequal(unknowns(sys), [sys.μ[i] for i in vcat(sys.iter_1, sys.iter_m)])
sys_central = generate_central_moment_eqs(rn, 2)
@test isequal(unknowns(sys_central), vcat([sys_central.μ[i] for i in sys_central.iter_1], [sys_central.M[i] for i in sys_central.iter_m]))

# corner case - a linear propensity with rate coefficient 1
rn = @reaction_network begin
    1, X → 0
end
sys = generate_raw_moment_eqs(rn, 2)
μ = sys.μ
@test isequal(D(μ[(1,)]) ~ -μ[(1,)], get_eqs(sys)[1])

# check that q_order is at least m_order
rn = @reaction_network begin
    k, 0 → X
end
@test length(get_eqs(generate_raw_moment_eqs(rn, 2))) == 2
@test length(get_eqs(generate_central_moment_eqs(rn, 2))) == 2
@test_throws ArgumentError generate_central_moment_eqs(rn, 3, 2)

# non-polynomial propensities and time-dependent coefficients
rn = @reaction_network begin
    (X^1.5), X ⇒ Y
end
@test_throws ErrorException generate_raw_moment_eqs(rn, 2)
@test_throws ErrorException generate_central_moment_eqs(rn, 2)

rn = @reaction_network begin
    (c₁ * sin(exp(t)) + Y^(3 + 1)), X ⇒ Y
end
eqs = generate_raw_moment_eqs(rn, 2)
@test eqs.q_order == 5

rn_divpow = @reaction_network begin
    k * (X / Ω)^2, 2X → 3X
end
rn_divpow_ref = @reaction_network begin
    (k / Ω^2) * X^2, 2X → 3X
end
for gen in (generate_raw_moment_eqs, generate_central_moment_eqs)
    eq1 = gen(rn_divpow, 2)
    eq2 = gen(rn_divpow_ref, 2)
    @test eq1.q_order == 5
    @test all(iszero(value(simplify(e1.rhs - e2.rhs; expand = true))) for (e1, e2) in zip(get_eqs(eq1), get_eqs(eq2)))
end
