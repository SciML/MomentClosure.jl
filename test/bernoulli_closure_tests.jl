using MomentClosure
using MomentClosure: define_M, define_μ
using Test
using Catalyst
using ModelingToolkitBase: equations, get_eqs, parameters, unknowns
using Distributions
using Symbolics: arguments, substitute, value, get_variables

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

@parameters p
# register only once per process (other test files may have registered it already)
if parentmodule(which(Distributions.Geometric, Tuple{Num})) === Distributions
    @register_symbolic Distributions.Geometric(p)
end
m = rand(Distributions.Geometric(p))

rn = @reaction_network begin
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p, g --> g + $m * P
    γ_p, P --> 0
end

binary_vars = [1]

μ = define_μ(2, 4, default_t())
M = define_M(2, 4, default_t())
sys = generate_central_moment_eqs(rn, 2, combinatoric_ratelaws = false)

closed_eqs = moment_closure(sys, "zero", binary_vars)
@test length(unknowns(closed_eqs)) == 4 && isequal(get_closure(closed_eqs)[M[0, 4]], 0)

closed_eqs = moment_closure(sys, "normal", binary_vars)
@test length(unknowns(closed_eqs)) == 4 && isequal(get_closure(closed_eqs)[M[0, 4]], 3 * M[0, 2]^2)

closed_eqs = moment_closure(sys, "log-normal", binary_vars)
expr1 = expand(get_closure(closed_eqs)[M[0, 3]])
expr2 = M[0, 2]^3 * μ[0, 1]^-3 + 3 * M[0, 2]^2 * μ[0, 1]^-1
@test length(unknowns(closed_eqs)) == 4 && iszero(simplify(expr1 - expr2))

closed_eqs = moment_closure(sys, "poisson", binary_vars)
@test length(unknowns(closed_eqs)) == 4 && isequal(get_closure(closed_eqs)[M[0, 3]], μ[0, 1])

closed_eqs = moment_closure(sys, "gamma", binary_vars)
expr1 = get_closure(closed_eqs)[M[0, 3]]
expr2 = 2 * M[0, 2]^2 * μ[0, 1]^-1
@test length(unknowns(closed_eqs)) == 4 && symeq(expr1, expr2)

closed_eqs = moment_closure(sys, "derivative matching", binary_vars)
expr1 = expand(get_closure(closed_eqs)[sys.M[0, 3]])
expr2 = M[0, 2]^3 * μ[0, 1]^-3 + 3 * M[0, 2]^2 * μ[0, 1]^-1
@test length(unknowns(closed_eqs)) == 4 && iszero(simplify(expr1 - expr2))

sys = generate_raw_moment_eqs(rn, 2)

closed_eqs = moment_closure(sys, "zero", binary_vars)
@test length(unknowns(closed_eqs)) == 4

closed_eqs = moment_closure(sys, "normal", binary_vars)
@test length(unknowns(closed_eqs)) == 4

closed_eqs = moment_closure(sys, "log-normal", binary_vars)
@test length(unknowns(closed_eqs)) == 4

closed_eqs = moment_closure(sys, "poisson", binary_vars)
@test length(unknowns(closed_eqs)) == 4

closed_eqs = moment_closure(sys, "gamma", binary_vars)
@test length(unknowns(closed_eqs)) == 4

closed_eqs = moment_closure(sys, "derivative matching", binary_vars)
@test length(unknowns(closed_eqs)) == 4

# The binary species need not come first: with P first and g second, each closure gives the same
# equations up to swapping the moment indices, and only states remain on the right-hand sides
@unpack g, P = rn
moment_vars(eqs) = merge(
    eqs isa MomentClosure.CentralMomentEquations ? Dict(k => value(v) for (k, v) in eqs.M if sum(k) > 1) : Dict(),
    Dict(k => value(v) for (k, v) in eqs.μ)
)
lhs_var(eq) = only(arguments(value(eq.lhs)))
for generate in (generate_raw_moment_eqs, generate_central_moment_eqs)
    sys_g = generate(rn, 2; smap = Dict(g => 1, P => 2), combinatoric_ratelaws = false)
    sys_P = generate(rn, 2; smap = Dict(P => 1, g => 2), combinatoric_ratelaws = false)
    vars_g, vars_P = moment_vars(sys_g), moment_vars(sys_P)
    swap = Dict(v => vars_g[reverse(k)] for (k, v) in vars_P if haskey(vars_g, reverse(k)))
    for closure in (
            "normal", "log-normal", "poisson", "zero", "gamma", "derivative matching",
            "conditional gaussian", "conditional derivative matching",
        )
        closed_g = get_odes(moment_closure(sys_g, closure, [1]))
        closed_P = get_odes(moment_closure(sys_P, closure, [2]))
        known = vcat(unknowns(closed_P), parameters(closed_P))
        rhs_g = Dict(lhs_var(eq) => eq.rhs for eq in equations(closed_g))
        @test all(equations(closed_P)) do eq
            all(v -> any(isequal(v), known), get_variables(eq.rhs)) &&
                symeq(substitute(eq.rhs, swap), rhs_g[swap[lhs_var(eq)]])
        end
    end
end

# For the reaction g + P → g, the equations for ⟨P⟩ and ⟨gP⟩ are closed once ⟨g²P⟩ = ⟨gP⟩ is used,
# so every closure applied after Bernoulli reduction must leave the equations unchanged
rn_feedback = @reaction_network begin
    k_on * (1 - g), 0 --> g
    k_off, g --> 0
    k_p, g --> g + P
    k_d, g + P --> g
    γ_p, P --> 0
end
sys = generate_raw_moment_eqs(rn_feedback, 2)
exact_rhs = Dict(lhs_var(eq) => eq.rhs for eq in get_eqs(bernoulli_moment_eqs(sys, [1])))
for closure in ("zero", "normal", "log-normal", "poisson", "gamma", "derivative matching")
    closed_rhs = Dict(lhs_var(eq) => eq.rhs for eq in get_eqs(moment_closure(sys, closure, [1])))
    @test all(m -> symeq(closed_rhs[value(m)], exact_rhs[value(m)]), (sys.μ[0, 1], sys.μ[1, 1]))
end

# binary_vars must be species indices
@test_throws ArgumentError bernoulli_moment_eqs(sys, [3])
