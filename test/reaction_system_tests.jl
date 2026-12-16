using Test
using MomentClosure
using Catalyst
using ModelingToolkitBase: t_nounits as t
using ModelingToolkitBase: get_eqs, get_tstops, initial_conditions, iscomplete
using SciMLBase: ODEProblem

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

# features that moment equations do not support raise an error
rn_equations = @reaction_network begin
    @equations D(V) ~ -V
    k * V, 0 --> X
end

rn_events = @reaction_network begin
    @discrete_events [5.0] => [p => 2p]
    p, 0 --> X
end

rn_brownians = @reaction_network begin
    @brownians B
    @equations D(V) ~ -V + B
    k, 0 --> X
end

for rn_unsupported in (rn_equations, rn_events, rn_brownians), generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    @test_throws ArgumentError generate(rn_unsupported, 2)
    @test_throws ArgumentError generate(rn_unsupported, 2; langevin = true)
end

# network must have reactions
rn_empty = @reaction_network begin
    @species X(t)
end
for generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    @test_throws ArgumentError generate(rn, 0) # m_order must be positive
    @test_throws ArgumentError generate(rn_empty, 2)
end

# observables are dropped
rn_observables = @reaction_network begin
    @observables Xtot ~ 2X
    (b, d), 0 <--> X
end

rn_plain = @reaction_network begin
    (b, d), 0 <--> X
end

@test isequal(get_eqs(generate_raw_moment_eqs(rn_observables, 2)), get_eqs(generate_raw_moment_eqs(rn_plain, 2)))

# extra parameter information is carried over
@parameters k q d
@parameters k2 = 2k

rxs = [Reaction(k2 * q, nothing, [X]), Reaction(d, [X], nothing)]
rn_forward = complete(
    ReactionSystem(rxs, t, [X], [k, k2, q, d]; name = :forward, initial_conditions = [q => 3.0, X => 10], tstops = [2.5])
)

open_eqs = generate_raw_moment_eqs(rn_forward, 2)
for eqs in (open_eqs, moment_closure(open_eqs, "zero"), generate_central_moment_eqs(rn_forward, 2; langevin = true))
    odes = get_odes(eqs)
    @test get_tstops(odes) == [2.5]
    @test isequal(initial_conditions(odes)[q], initial_conditions(rn_forward)[q])
    @test haskey(initial_conditions(rn_forward), X) && !haskey(initial_conditions(odes), X)
end

oprob = ODEProblem(moment_closure(open_eqs, "zero"), [X => 10], (0.0, 1.0), [k => 1.5, d => 0.1])
@test oprob.ps[q] == 3.0 && oprob.ps[k2] == 3.0

# returned systems are complete
@test iscomplete(get_odes(open_eqs)) && iscomplete(get_odes(moment_closure(open_eqs, "zero")))
@test isequal(get_odes(open_eqs).k, k)
odes = get_odes(moment_closure(open_eqs, "zero"))
@test ODEProblem(odes, [unknowns(odes) .=> 0.0; [k => 1.5, d => 0.1]], (0.0, 1.0)) isa ODEProblem

# networks must be complete (and flattened)
@species Y(t)
@named inner = ReactionSystem([Reaction(k, nothing, [Y]), Reaction(d, [Y], nothing)], t)
@named outer = ReactionSystem([Reaction(k, [X], nothing)], t, [X], [k]; systems = [inner])
@test_throws ArgumentError generate_raw_moment_eqs(outer, 2)
outer = complete(outer)
oprob = ODEProblem(
    moment_closure(generate_raw_moment_eqs(outer, 2), "zero"), [outer.X => 1, outer.inner.Y => 0], (0.0, 1.0),
    [outer.k => 1.0, outer.inner.k => 2.0, outer.inner.d => 0.5]
)
@test oprob.ps[outer.inner.k] == 2.0

# spatial networks are not supported
@parameters x
@named rn_spatial = ReactionSystem([Reaction(k, nothing, [X])], t, [X], [k]; spatial_ivs = [x])
@test_throws ArgumentError generate_raw_moment_eqs(complete(rn_spatial), 2)

# moment equations keep their species when Catalyst empties its cached speciesmap(rn)
raw, central = generate_raw_moment_eqs(rn, 2), generate_central_moment_eqs(rn, 2)
closed = moment_closure(raw, "normal")
Catalyst.reset_networkproperties!(rn)
for eqs in (raw, central, closed)
    @test length(speciesmap(eqs)) == numspecies(rn)
end
@test isequal(raw_moment(raw, X^2), raw.μ[2, 0])
@test isequal(central_moment(central, X^2), central.M[2, 0])
ps = [:c₁ => 1.0, :c₂ => 1.0, :c₃ => 1.0, :c₄ => 1.0, :Ω => 1.0]
@test ODEProblem(closed, [:X => 10, :Y => 5], (0.0, 1.0), ps) isa ODEProblem
