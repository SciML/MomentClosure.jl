using Test
using MomentClosure
using Catalyst
using ModelingToolkit: t_nounits as t
using ModelingToolkitBase: get_eqs

@parameters c₁, c₂, c₃, c₄, Ω
@species X(t), Y(t)

S_mat = [
    1 -1  1 -1;
    -1  1  0  0
]
# NOTE: only holds if combinatoric_ratelaws=false
a = [c₁ * X * Y * (X - 1) / Ω^2, c₂ * X, c₃ * Ω, c₄ * X]

rn = @reaction_network begin
    @parameters c₁ c₂ c₃ c₄ Ω
    (c₁ / Ω^2), 2X + Y → 3X
    (c₂), X → Y
    (Ω * c₃, c₄), 0 ↔ X
end
smap = speciesmap(rn)

@test isequal(get_stoichiometry(rn, smap), S_mat)
@test isequal(propensities(rn, combinatoric_ratelaws = false), a)

# disable combinatoric rate laws via the DSL option
rn_noncomb = @reaction_network begin
    @combinatoric_ratelaws false
    @parameters c₁ c₂ c₃ c₄ Ω
    (c₁ / Ω^2), 2X + Y → 3X
    (c₂), X → Y
    (Ω * c₃, c₄), 0 ↔ X
end

# check that explicit keyword overrides the default setting
@test isequal(propensities(rn_noncomb), a)
@test isequal(propensities(rn_noncomb, combinatoric_ratelaws = true), propensities(rn))
@test !isequal(propensities(rn), a)

# pass to the moment equations
for generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    @test isequal(
        get_eqs(generate(rn_noncomb, 2)),
        get_eqs(generate(rn, 2, combinatoric_ratelaws = false))
    )
    @test isequal(
        get_eqs(generate(rn_noncomb, 2, combinatoric_ratelaws = true)),
        get_eqs(generate(rn, 2))
    )
end

# constant species are treated as parameters
rn_const = @reaction_network begin
    @parameters C [isconstantspecies = true]
    k, C --> X
    d, X --> 0
end
@unpack C, k, d = rn_const
@test isequal(get_stoichiometry(rn_const, speciesmap(rn_const)), [1 -1])
for generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    eqs = generate(rn_const, 2)
    @test isequal(get_eqs(eqs)[1].rhs, C * k - d * eqs.μ[(1,)])
end
