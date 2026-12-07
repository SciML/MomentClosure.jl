using MomentClosure
using MomentClosure: ClosedMomentEquations
using Catalyst
using Distributions
using ModelingToolkitBase: get_iv, parameters, unknowns
using Symbolics: get_variables, value
using Test

@parameters b
# register only once per process (other test files may have registered it already)
if parentmodule(which(Distributions.Geometric, Tuple{Num})) === Distributions
    @register_symbolic Distributions.Geometric(p)
end
m = rand(Distributions.Geometric(1 / (1 + b)))

rn_gene = @reaction_network begin
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p, g --> g + $m * P
    γ_p, P --> 0
end

rn_nonlinear = @reaction_network begin
    (c₁ / Ω^2), 2X + Y → 3X
    (c₂), X → Y
    (Ω * c₃, c₄), 0 ↔ X
end

closures = ["zero", "normal", "log-normal", "poisson", "gamma", "derivative matching"]
cond_closures = ["conditional gaussian", "conditional derivative matching"]

raw_gene = generate_raw_moment_eqs(rn_gene, 2, combinatoric_ratelaws = false)
central_gene = generate_central_moment_eqs(rn_gene, 2, combinatoric_ratelaws = false)
raw_nonlinear = generate_raw_moment_eqs(rn_nonlinear, 2, combinatoric_ratelaws = false)
central_nonlinear = generate_central_moment_eqs(rn_nonlinear, 2, 4, combinatoric_ratelaws = false)

closed_eqs = ClosedMomentEquations[]
for sys in (raw_gene, central_gene)
    append!(closed_eqs, moment_closure(sys, c, bv) for c in closures for bv in (Int[], [1]))
    append!(closed_eqs, moment_closure(sys, c, [1]) for c in cond_closures)
end
for sys in (raw_nonlinear, central_nonlinear)
    append!(closed_eqs, moment_closure(sys, c) for c in closures)
end

# every resolved moment is expressed in system unknowns and parameters
function resolved_in_unknowns(eqs)
    allowed = Set(value.(vcat(unknowns(eqs), parameters(get_odes(eqs)), get_iv(eqs))))
    return all(v -> issubset(get_variables(v), allowed), values(eqs.resolved))
end

@testset "resolved moments of closed systems" begin
    for eqs in closed_eqs
        @test resolved_in_unknowns(eqs)
    end
end

@testset "resolved moments of Bernoulli-reduced systems" begin
    for sys in (raw_gene, central_gene)
        @test isempty(sys.resolved)
        reduced = bernoulli_moment_eqs(sys, [1])
        @test !isempty(reduced.resolved)
        # simplifying again keeps the reductions
        @test isequal(bernoulli_moment_eqs(reduced, [1]).resolved, reduced.resolved)
    end
end
