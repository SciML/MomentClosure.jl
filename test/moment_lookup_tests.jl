using MomentClosure
using Catalyst
using ModelingToolkitBase: unknowns
using OrdinaryDiffEqTsit5
using SymbolicIndexingInterface: getname
using Symbolics: expand, get_variables, value
using Test

# promoter g (binary) and protein P
rn = @reaction_network begin
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p, g --> g + P
    γ_p, P --> 0
end
g, P = species(rn)

raw = generate_raw_moment_eqs(rn, 2)
central = generate_central_moment_eqs(rn, 2)
μ, M = raw.μ, central.M

closures = ["zero", "normal", "log-normal", "poisson", "gamma", "derivative matching"]
binary_closures = vcat(closures, ["conditional gaussian", "conditional derivative matching"])
raw_binary = [moment_closure(raw, c, [1]) for c in binary_closures]
closed_eqs = vcat(
    raw_binary,
    [moment_closure(central, c, [1]) for c in binary_closures],
    [moment_closure(sys, c) for sys in (raw, central) for c in closures]
)
closed = moment_closure(raw, "normal", [1])
pmap = [rn.k_on => 0.5, rn.k_off => 0.02, rn.k_p => 6.0, rn.γ_p => 0.3]
prob = ODEProblem(closed, [g => 1, P => 5], (0.0, 10.0), pmap)
sol = solve(prob, Tsit5(); saveat = 1.0)

# every moment up to q_order resolves to an expression in the unknowns
function lookups_in_unknowns(eqs)
    allowed = Set(value.(unknowns(eqs)))
    return all(MomentClosure.construct_iter_all(2, eqs.open_eqs.q_order)) do (i, j)
        all(f -> issubset(get_variables(f(eqs, g^i * P^j)), allowed), (raw_moment, central_moment))
    end
end

@testset "lookup covers every moment of closed systems" begin
    for eqs in closed_eqs
        @test lookups_in_unknowns(eqs)
    end
end

@testset "Bernoulli reduction" begin
    for sys in (raw, central)
        reduced = bernoulli_moment_eqs(sys, [1])
        # simplifying again keeps the reductions
        @test isequal(bernoulli_moment_eqs(reduced, [1]).resolved, reduced.resolved)
    end
    @test isequal(raw_moment(raw, g^2 * P^2), μ[2, 2])
    @test isequal(raw_moment(bernoulli_moment_eqs(raw, [1]), g^2 * P^2), μ[1, 2])
    # every closure applies the reduction first
    for eqs in raw_binary
        @test isequal(raw_moment(eqs, g^3), μ[1, 0])
        @test isequal(raw_moment(eqs, g^2 * P^2), raw_moment(eqs, g * P^2))
    end
end

@testset "lookup in a solved closed system" begin
    Eg, EP, EP², EgP = sol[μ[1, 0]], sol[μ[0, 1]], sol[μ[0, 2]], sol[μ[1, 1]]
    # reduction and closure composed: ⟨g²P²⟩ = ⟨gP²⟩ = ⟨g⟩⟨P²⟩ + 2⟨P⟩(⟨gP⟩ - ⟨g⟩⟨P⟩)
    @test sol[raw_moment(closed, g^2 * P^2)] ≈ @. Eg * EP² + 2EP * (EgP - Eg * EP)
    @test sol[raw_moment(closed, g * P^2)] ≈ @. Eg * EP² + 2EP * (EgP - Eg * EP)
    @test sol[raw_moment(closed, P^4)] ≈ @. 3EP²^2 - 2EP^4
    @test sol[raw_moment(closed, g^2)] ≈ Eg
    @test sol[central_moment(closed, g^2)] ≈ @. Eg * (1 - Eg)
    # constants are returned as Num, so the solution does not read them as indices
    @test raw_moment(closed, 1) isa Num && sol[raw_moment(closed, 1)] == 1
    @test central_moment(closed, g) isa Num && sol[central_moment(closed, g)] == 0
end

@testset "moment references" begin
    # same values as the two-argument lookup
    @test sol[raw_moment(g * P^2)] == sol[raw_moment(closed, g * P^2)]
    @test sol(2.5; idxs = central_moment(P^2)) == sol(2.5; idxs = central_moment(closed, P^2))
    @test prob[raw_moment(P^3)] == prob[raw_moment(closed, P^3)]
    integrator = init(prob, Tsit5())
    step!(integrator)
    @test integrator[raw_moment(P^3)] == integrator[raw_moment(closed, P^3)]
    Eg = sol[μ[1, 0]]
    @test sol[[raw_moment(g), raw_moment(g^2)]] == [[x, x] for x in Eg]
    @test sol[(raw_moment(g), raw_moment(g^2))] == [(x, x) for x in Eg]
    @test sol[central_moment(g)] == zero.(sol.t) # a trajectory, not a scalar
    # labels name the requested moment (⟨g⟩ and ⟨g²⟩ are both μ₁₀)
    @variables A B AB
    refs = [
        raw_moment(g), raw_moment(g^2), raw_moment(P^2 * g), central_moment(P^2 * g),
        raw_moment(A * B), raw_moment(AB),
    ]
    @test getname.(refs) == Symbol.(["⟨g⟩", "⟨g²⟩", "⟨g·P²⟩", "M[g, P²]", "⟨A·B⟩", "⟨AB⟩"])
    # each solution resolves a reference with its own closure and parameters
    closed_ln = moment_closure(raw, "log-normal", [1])
    sol_ln = solve(ODEProblem(closed_ln, [g => 1, P => 5], (0.0, 10.0), pmap), Tsit5(); saveat = 1.0)
    r = raw_moment(P^3)
    @test (sol[r], sol_ln[r], sol[r]) ==
        (sol[raw_moment(closed, P^3)], sol_ln[raw_moment(closed_ln, P^3)], sol[raw_moment(closed, P^3)])
    @test sol[r] != sol_ln[r]
    remade = solve(remake(prob; p = [rn.k_on => 1.5]), Tsit5(); saveat = 1.0)
    @test remade[r] == remade[raw_moment(closed, P^3)]
    # errors
    plain = ODEProblem(get_odes(closed), [unknowns(prob.f.sys) .=> prob.u0; pmap], (0.0, 10.0))
    @test_throws ArgumentError plain[raw_moment(P)] # no stored equations
    @test_throws ArgumentError prob[raw_moment(rn.k_on * g)] # not a species
    for mono in (2g, g + P, Num(1)) # not a monomial
        @test_throws ArgumentError raw_moment(mono)
    end
end

@testset "lookup in open systems" begin
    @test isequal(raw_moment(central, P), central.μ[0, 1])
    @test isequal(raw_moment(raw, P * g^2), μ[2, 1])
    @test isequal(central_moment(central, g * P^2), M[1, 2])
    @test isequal(central_moment(moment_closure(central, "zero", [1]), P^3), 0)
    @test iszero(expand(central_moment(bernoulli_moment_eqs(central, [1]), g^2) - (μ[1, 0] - μ[1, 0]^2)))
    # conversions between raw and central moments
    @test iszero(expand(central_moment(raw, g * P) - (μ[1, 1] - μ[1, 0] * μ[0, 1])))
    @test iszero(expand(central_moment(raw, P^3) - (μ[0, 3] - 3μ[0, 1] * μ[0, 2] + 2μ[0, 1]^3)))
    @test iszero(expand(raw_moment(central, g * P) - (M[1, 1] + μ[1, 0] * μ[0, 1])))

    # custom species order
    swapped = generate_raw_moment_eqs(rn, 2; smap = Dict(P => 1, g => 2))
    @test isequal(raw_moment(swapped, g^2 * P), swapped.μ[1, 2])
    @test isequal(central_moment(central, (1, 2)), M[1, 2])

    # namespaced species with the same name
    rn_a = @network_component a begin
        k, 0 --> X
    end
    rn_b = @network_component b begin
        k, X --> 0
    end
    rn_ab = complete(compose(ReactionSystem(Reaction[], default_t(); name = :ab), [rn_a, rn_b]))
    aX, bX = species(rn_ab)
    eqs_ab = generate_raw_moment_eqs(rn_ab, 2)
    @test isequal(raw_moment(eqs_ab, aX * bX), eqs_ab.μ[1, 1])

    # invalid monomials and orders
    for mono in (2, g + P, g^(1 // 2), aX)
        @test_throws ArgumentError raw_moment(raw, mono)
    end
    @test_throws ArgumentError raw_moment(raw, P^5)
    @test_throws ArgumentError raw_moment(raw, (2,))
end

@testset "open moments" begin
    @test isequal(open_moments(raw), [μ[1, 2], μ[2, 2], μ[1, 3]])
    # ⟨g²P²⟩ appears only in the equation for ⟨g²⟩, removed by the reduction
    @test isequal(open_moments(bernoulli_moment_eqs(raw, [1])), [μ[1, 2], μ[1, 3]])
    @test isequal(open_moments(central), [M[2, 1], M[1, 2], M[0, 3], M[2, 2], M[1, 3]])
end

@testset "moment collections" begin
    ffl = @reaction_network begin
        kx, 0 --> X
        dx, X --> 0
        ky, X --> X + Y
        dy, Y --> 0
        a, X --> X + Z
        b, Y --> Y + Z
        dz, Z --> 0
    end
    X, Y, Z = species(ffl)
    eqs = generate_raw_moment_eqs(ffl, 2)
    joint = [raw_moment(eqs, m) for m in (X, Z, X^2, X * Z, Z^2)]
    @test isequal(moments(eqs, [X, Z]), joint)
    @test isequal(moments(eqs, [:Z, :X, :X]), joint) # input order and repeats have no effect
    @test isequal(raw_moments(eqs, X; order = 1), [raw_moment(eqs, X)])
    @test isequal(
        central_moments(eqs, [X, Z]),
        [raw_moment(eqs, X); raw_moment(eqs, Z); [central_moment(eqs, m) for m in (X^2, X * Z, Z^2)]]
    )
    @test length(moments(eqs)) == binomial(3 + 2, 2) - 1
    @test isempty(moments(eqs, Symbol[]))
    for kwargs in ((order = 0,), (order = 1.5,), (order = 3,), (moment_type = :mixed,))
        @test_throws ArgumentError moments(eqs; kwargs...)
    end
    @test_throws ArgumentError moments(eqs, [:W])
    @test_throws ArgumentError raw_moment(eqs, [X, Z])

    # Bernoulli reduction removes ⟨g²⟩ = ⟨g⟩ and keeps the variance of g
    reduced_eqs = bernoulli_moment_eqs(raw, [1])
    @test isequal(central_moments(reduced_eqs, g), [μ[1, 0], central_moment(reduced_eqs, g^2)])
    @test sol[moments(closed)] == sol[[μ[1, 0], μ[0, 1], μ[1, 1], μ[0, 2]]]
end
