using MomentClosure, Symbolics, ModelingToolkitBase, Catalyst
using ModelingToolkitBase: get_iv, get_eqs
using MomentClosure: define_μ, define_M, central_to_raw_moments
using Test
using ModelingToolkitBase: t_nounits as t, D_nounits as D

@variables x(t)
@parameters κ, θ, σ

# Cox-Ingersoll-Ross model for interest rate forecasting
# moment equations are naturally closed
cir_model = SDESystem([D(x) ~ κ * (θ - x)], [σ * x^(1 // 2)], t, [x], [κ, θ, σ], name = :cir)

cir_moments = generate_raw_moment_eqs(cir_model, 2)
μ = cir_moments.μ
@test isequal(
    get_eqs(cir_moments.odes), [
        D(μ[(1,)]) ~ expand(κ * (θ - μ[(1,)])),
        D(μ[(2,)]) ~ expand(2 * κ * (θ * μ[(1,)] - μ[(2,)]) + σ^2 * μ[(1,)]),
    ]
)

cir_central_moments = generate_central_moment_eqs(cir_model, 2)
# Compare the generated equations rather than the whole System: ModelingToolkit tags
# each freshly constructed System with a unique id, so two semantically identical
# systems are never `isequal`.
@test isequal(get_eqs(get_odes(cir_central_moments)), get_eqs(get_odes(generate_central_moment_eqs(cir_model, 2, 2))))
μ, M = cir_central_moments.μ, cir_central_moments.M
@test isequal(
    get_eqs(cir_central_moments), [
        D(μ[(1,)]) ~ expand(κ * (θ - μ[(1,)])),
        D(M[(2,)]) ~ expand(σ^2 * μ[(1,)] - 2 * κ * M[(2,)]),
    ]
)

## Chemical Reaction Networks via Chemical Langevin Equation
# unimolecular system
schloegl = @reaction_network begin
    @parameters k1 k2
    1.0, 2X → 3X
    1.0, 3X → 2X
    k1, ∅ → X
    k2, X → ∅
end

k1, k2 = parameters(schloegl)
for order in 2:6
    schloegl_moments = generate_raw_moment_eqs(schloegl, order; langevin = true, combinatoric_ratelaws = false)
    local μ = schloegl_moments.μ
    rhs(j) = j > 1 ? expand(
            j * (k1 * μ[(j - 1,)] - k2 * μ[(j,)] + (μ[(j + 1,)] - μ[(j,)]) - (μ[(j + 2,)] - 3 * μ[(j + 1,)] + 2 * μ[(j,)]))
            + j * (j - 1) / 2 * (k1 * μ[(j - 2,)] + k2 * μ[(j - 1,)] + (μ[(j,)] - μ[(j - 1,)]) + (μ[(j + 1,)] - 3 * μ[(j,)] + 2 * μ[(j - 1,)]))
        ) :
        expand(k1 * μ[(j - 1,)] - k2 * μ[(j,)] + (μ[(j + 1,)] - μ[(j,)]) - (μ[(j + 2,)] - 3 * μ[(j + 1,)] + 2 * μ[(j,)]))
    analytic_moment_eqs = [D(μ[(j,)]) ~ rhs(j) for j in 1:order]
    @test isequal(get_eqs(schloegl_moments), analytic_moment_eqs)
end

μ = define_μ(1, 4, t); M = define_M(1, 4, t)
schloegl_moments = generate_central_moment_eqs(schloegl, 2, 4, langevin = true, combinatoric_ratelaws = false)
expr = k1 + 4 * μ[(1,)]^2 + 4 * M[(2,)] - μ[(1,)]^3 - M[(3,)] - 3 * μ[(1,)] - k2 * μ[(1,)] - 3 * M[(2,)] * μ[(1,)]
@test isequal(get_eqs(schloegl_moments)[1].rhs, expr)
expr = k1 + 9 * M[(3,)] + k2 * μ[(1,)] + μ[(1,)]^3 + 19 * M[(2,)] * μ[(1,)] + μ[(1,)] - 2 * μ[(1,)]^2 -
    2 * M[(4,)] - 8 * M[(2,)] - 2 * k2 * M[(2,)] - 6 * μ[(1,)]^2 * M[(2,)] - 6 * M[(3,)] * μ[(1,)]
@test isequal(get_eqs(schloegl_moments)[2].rhs, expr)

# check if things work for multiple species
rn = @reaction_network begin
    @parameters c1 c2 c3 c4
    (c1), 2X + Y → 3X
    (c2), X → Y
    (c3, c4), 0 ↔ X
end

c1, c2, c3, c4 = parameters(rn)

for order in 2:10
    rn_moments = generate_raw_moment_eqs(rn, order; langevin = true, combinatoric_ratelaws = false)
    local μ = rn_moments.μ
    rhs(i, j) = (i >= 1 ? i * (c1 * (μ[(i + 1, j + 1)] - μ[(i, j + 1)]) - (c2 + c4) * μ[(i, j)] + c3 * μ[(i - 1, j)]) : 0) +
        (j >= 1 ? j * (-c1 * (μ[(i + 2, j)] - μ[(i + 1, j)]) + c2 * μ[(i + 1, j - 1)]) : 0) +
        1 / 2 * (
        (i >= 2 ? i * (i - 1) * (c1 * (μ[(i, j + 1)] - μ[(i - 1, j + 1)]) + (c2 + c4) * μ[(i - 1, j)] + c3 * μ[(i - 2, j)]) : 0) +
            (i >= 1 && j >= 1 ? 2 * i * j * (-c1 * (μ[(i + 1, j)] - μ[(i, j)]) - c2 * μ[(i, j - 1)]) : 0) +
            (j >= 2 ? j * (j - 1) * (c1 * (μ[(i + 2, j - 1)] - μ[(i + 1, j - 1)]) + c2 * μ[(i + 1, j - 2)]) : 0)
    )
    analytic_moment_eqs = [D(μ[iter]) ~ expand(rhs(iter...)) for iter in vcat(rn_moments.iter_1, rn_moments.iter_m)]
    @test isequal(analytic_moment_eqs, get_eqs(rn_moments))
end

raw_eqs = generate_raw_moment_eqs(rn, 2, langevin = true, combinatoric_ratelaws = false)
central_eqs = generate_central_moment_eqs(rn, 2, langevin = true, combinatoric_ratelaws = false)
μ = define_μ(2, 4, t)
central_to_raw = central_to_raw_moments(2, 4; iv = t)
subdict = Dict(μ[iter] => central_to_raw[iter] for iter in filter(x -> sum(x) > 1, raw_eqs.iter_all))

expr = expand(substitute(get_eqs(raw_eqs)[1].rhs, subdict))
@test isequal(expr, get_eqs(central_eqs)[1].rhs)
expr = expand(substitute(get_eqs(raw_eqs)[5].rhs - 2 * μ[0, 1] * get_eqs(raw_eqs)[2].rhs, subdict))
@test isequal(expr, get_eqs(central_eqs)[5].rhs)
expr = expand(substitute(get_eqs(raw_eqs)[4].rhs - μ[1, 0] * get_eqs(raw_eqs)[2].rhs - μ[0, 1] * get_eqs(raw_eqs)[1].rhs, subdict))
@test isequal(expr, get_eqs(central_eqs)[4].rhs)

# a custom species ordering (smap) must give the same equations up to relabelling the moments
smap_default = speciesmap(rn)
smap_shifted = Dict(s => mod1(i + 1, numspecies(rn)) for (s, i) in smap_default)
@test !isequal(smap_shifted, smap_default)
perm = [smap_shifted[s] for (s, _) in sort(collect(smap_default), by = last)]
shift(iter) = Tuple(iter[invperm(perm)[j]] for j in eachindex(iter))
function moment_vars(eqs)
    vars = Dict(k => Symbolics.value(v) for (k, v) in eqs.μ if sum(k) > 0)
    eqs isa MomentClosure.CentralMomentEquations &&
        merge!(vars, Dict(k => Symbolics.value(v) for (k, v) in eqs.M if sum(k) > 1))
    return vars
end
diffvar(eq) = only(Symbolics.arguments(eq.lhs))
for generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    eqs = generate(rn, 2; langevin = true, combinatoric_ratelaws = false)
    eqs_shifted = generate(rn, 2; langevin = true, combinatoric_ratelaws = false, smap = smap_shifted)
    vars, vars_shifted = moment_vars(eqs), moment_vars(eqs_shifted)
    relabel = Dict(vars_shifted[shift(k)] => v for (k, v) in vars)
    rhs = Dict(diffvar(eq) => eq.rhs for eq in get_eqs(eqs))
    @test all(get_eqs(eqs_shifted)) do eq
        isequal(expand(substitute(eq.rhs, relabel)), expand(rhs[relabel[diffvar(eq)]]))
    end
end


# diagonal noise (a noise vector): each equation has its own Wiener process
@variables y(t)
@parameters a b σ1 σ2
diag_sde = SDESystem([D(x) ~ -a * x, D(y) ~ -a * y], [σ1, σ2], t, [x, y], [a, σ1, σ2]; name = :diag)
μ = generate_raw_moment_eqs(diag_sde, 2).μ
@test any(isequal(D(μ[1, 1]) ~ -2a * μ[1, 1]), get_eqs(generate_raw_moment_eqs(diag_sde, 2)))
M = generate_central_moment_eqs(diag_sde, 2).M
@test !any(eq -> isequal(eq.lhs, D(M[1, 1])) && occursin("σ", string(eq.rhs)), get_eqs(generate_central_moment_eqs(diag_sde, 2)))

# the moments follow the order of the unknowns, not of the equations
reordered = SDESystem([D(y) ~ -b * y, D(x) ~ a - b * x], [0, 0], t, [x, y], [a, b]; name = :reordered)
μ = generate_raw_moment_eqs(reordered, 1).μ
@test isequal(get_eqs(generate_raw_moment_eqs(reordered, 1)), [D(μ[1, 0]) ~ a - b * μ[1, 0], D(μ[0, 1]) ~ -b * μ[0, 1]])
@test isequal(get_eqs(generate_central_moment_eqs(reordered, 1)), [D(μ[1, 0]) ~ a - b * μ[1, 0], D(μ[0, 1]) ~ -b * μ[0, 1]])

# Catalyst's chemical Langevin equation writes the noise as ν⋅sqrt(|a|):
# an SDE with noise manually written as ν⋅a^(1//2) should give the same moment equations
rn = @reaction_network begin
    @combinatoric_ratelaws false
    (α, β), X + X <--> Y
    (γ, δ), 0 <--> Y
    (ε, ζ), 0 <--> X
end
@unpack X, Y, α, β, γ, δ, ε, ζ = rn
cle = sde_model(rn)
props = [α * X^2, β * Y, γ, δ * Y, ε, ζ * X]
ν = [-2 2 0 0 1 -1; 1 -1 1 -1 0 0]
by_hand = SDESystem(equations(cle), ν .* permutedims(props .^ (1 // 2)), t, unknowns(cle), parameters(cle); name = :manual)
for gen in (generate_raw_moment_eqs, generate_central_moment_eqs)
    @test isequal(get_eqs(gen(cle, 3)), get_eqs(gen(by_hand, 3)))
end

# check that numeric coefficients stay exact
function numbers(x)
    x = Symbolics.value(x)
    x isa Number && return Any[x]
    Symbolics.iscall(x) || return Any[]
    return reduce(vcat, map(numbers, Symbolics.arguments(x)); init = Any[])
end

exact(c) = c isa Integer || (c isa Rational && !isone(denominator(c)))

for eqs in (generate_raw_moment_eqs(cle, 3), generate_central_moment_eqs(cle, 3), generate_raw_moment_eqs(rn, 3; langevin = true))
    @test all(exact, reduce(vcat, [numbers(eq.rhs) for eq in get_eqs(eqs)]))
end

rn_comb = @reaction_network begin
    k, 2X --> 0
    b, 0 --> X
end
for gen in (generate_raw_moment_eqs, generate_central_moment_eqs)
    for eqs in (gen(rn_comb, 2; langevin = true), gen(sde_model(rn_comb), 2))
        @test all(exact, reduce(vcat, [numbers(eq.rhs) for eq in get_eqs(eqs)]))
    end
end

# noise scaling for SDEs
rn_scaled = @reaction_network begin
    @parameters η
    @default_noise_scaling η
    (b, d), 0 <--> X
end
@unpack η = rn_scaled
for gen in (generate_raw_moment_eqs, generate_central_moment_eqs)
    eqs = gen(rn_scaled, 2; langevin = true)
    @test any(eq -> any(isequal(η), Symbolics.get_variables(eq.rhs)), get_eqs(eqs))
    @test isequal(get_eqs(eqs), get_eqs(gen(sde_model(rn_scaled), 2)))
end

# SDEs with brownians should match the same SDEs with a noise matrix
@variables V(t) W(t)
@parameters a c
@brownians B1 B2
brownian_eqs = [D(V) ~ a - c * V + sqrt(a) * B1, D(W) ~ c * V - W - sqrt(a) * B1 + V * B2]
with_brownians = System(brownian_eqs, t, [V, W], [a, c], [B1, B2]; name = :with_brownians)
with_noise = SDESystem(
    [D(V) ~ a - c * V, D(W) ~ c * V - W], [sqrt(a) 0; -sqrt(a) V], t, [V, W], [a, c]; name = :with_noise
)
for gen in (generate_raw_moment_eqs, generate_central_moment_eqs)
    @test isequal(get_eqs(gen(with_brownians, 2)), get_eqs(gen(with_noise, 2)))
end
μ_VW = generate_raw_moment_eqs(with_brownians, 2).μ
@test isequal(
    get_eqs(generate_raw_moment_eqs(with_brownians, 2))[4].rhs,
    expand(a * μ_VW[(0, 1)] - c * μ_VW[(1, 1)] + c * μ_VW[(2, 0)] - μ_VW[(1, 1)] - a)
)
