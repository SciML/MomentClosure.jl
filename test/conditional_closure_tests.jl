using MomentClosure
using MomentClosure: define_M, define_μ
using Symbolics: value, expand, simplify
using Distributions
using Test
using Catalyst
using ModelingToolkitBase: get_eqs

symeq(a, b) = isequal(value(simplify(a - b; expand = true)), 0)

@parameters p, b
# register only once per process (other test files may have registered it already)
if parentmodule(which(Distributions.Geometric, Tuple{Num})) === Distributions
    @register_symbolic Distributions.Geometric(p)
end
m = rand(Distributions.Geometric(1 / (1 + b))) # b - mean burst size => p = 1/(1+b)

rn = @reaction_network begin
    k_on * (1 - g), 0 --> g
    k_off * P^2, g --> 0
    k_p, g --> g + $m * P
    γ_p, P --> 0
end

binary_vars = [1]
@parameters k_on, k_off, k_p, γ_p
μ = define_μ(2, 5, default_t())
M = define_M(2, 5, default_t())

sys = generate_raw_moment_eqs(rn, 3)
expr1 = get_eqs(sys)[4].rhs
expr2 = k_on * μ[0, 1] + b * k_p * μ[2, 0] - k_off * μ[1, 3] - (k_on + γ_p) * μ[1, 1]
@test isequal(expr1, expr2)
@test length(get_eqs(sys)) == 9

sys_clean = bernoulli_moment_eqs(sys, binary_vars)
expr1 = get_eqs(sys_clean)[3].rhs
expr2 = k_on * μ[0, 1] + b * k_p * μ[1, 0] - k_off * μ[1, 3] - k_on * μ[1, 1] - γ_p * μ[1, 1]
@test isequal(expr1, expr2)
@test length(get_eqs(sys_clean)) == 6

@test_throws ErrorException moment_closure(sys, "conditional derivative matching")

closed_eqs = moment_closure(sys, "conditional gaussian", binary_vars)
expr1 = get_closure(closed_eqs)[μ[1, 4]]
expr2 = 4 * μ[1, 1] * μ[1, 3] * μ[1, 0]^-1 + 3 * μ[1, 2]^2 * μ[1, 0]^-1 - 12 * μ[1, 2] * μ[1, 1]^2 * μ[1, 0]^-2 + 6 * μ[1, 1]^4 * μ[1, 0]^-3
@test isequal(expr1, simplify(expr2))
expr1 = get_closure(closed_eqs)[μ[1, 3]]
expr2 = 3 * μ[1, 2] * μ[1, 1] * μ[1, 0]^-1 - 2 * μ[1, 1]^3 * μ[1, 0]^-2
@test isequal(expr1, simplify(expr2))

closed_eqs = moment_closure(sys, "conditional derivative matching", binary_vars)
expr1 = get_closure(closed_eqs)[μ[1, 4]]
expr2 = μ[1, 3]^4 * μ[1, 1]^4 * μ[1, 0]^-1 * μ[1, 2]^-6
@test symeq(expr1, expr2)
expr1 = get_closure(closed_eqs)[μ[1, 3]]
expr2 = μ[1, 2]^3 * μ[1, 0] * μ[1, 1]^-3
@test symeq(expr1, expr2)

sys = generate_central_moment_eqs(rn, 3, 5)
expr1 = get_eqs(sys)[1].rhs
expr2 = -k_off * M[1, 2] - k_on * μ[1, 0] - k_off * M[0, 2] * μ[1, 0] - 2 * k_off * M[1, 1] * μ[0, 1] - k_off * μ[1, 0] * μ[0, 1]^2 + k_on
@test isequal(expand(expr1), expr2)
@test length(get_eqs(sys)) == 9

sys_clean = bernoulli_moment_eqs(sys, binary_vars)
expr1 = expand(get_eqs(sys_clean)[3].rhs)
expr2 = b * k_p * μ[1, 0] - k_off * M[1, 3] - k_on * M[1, 1] - M[1, 1] * γ_p - b * k_p * μ[1, 0]^2 - k_off * M[0, 3] * μ[1, 0] -
    k_off * M[1, 1] * μ[0, 1]^2 - 2 * k_off * M[1, 2] * μ[0, 1] - 2 * k_off * M[0, 2] * μ[0, 1] * μ[1, 0]
@test isequal(expr1, expr2)
@test length(get_eqs(sys_clean)) == 6

closed_eqs = moment_closure(sys, "conditional gaussian", binary_vars)
expr1 = expand(get_closure(closed_eqs)[M[0, 5]])
expr2 = 10 * M[0, 2] * M[0, 3] + 5 * M[0, 4] * μ[0, 1] - 15 * μ[0, 1] * M[0, 2]^2
@test isequal(expr1, expr2)

# M₁₄ for g ~ Bernoulli(w), P | g ~ Normal(n + g, v_g): translating the count n
# leaves the central moments unchanged, so large n must not cancel catastrophically
w, v0, v1 = 0.3, 0.2, 0.5
d0, d1 = -w, 1 - w
M02 = (1 - w) * (v0 + d0^2) + w * (v1 + d1^2)
M11 = w * d1
M03 = (1 - w) * (d0^3 + 3 * d0 * v0) + w * (d1^3 + 3 * d1 * v1)
M12 = w * (d1^2 + v1) - w * M02
M13 = w * (d1^3 + 3 * d1 * v1) - w * M03
M14 = w * (d1^4 + 6 * d1^2 * v1 + 3 * v1^2) - w * 3 * M02^2
for n in (2, 10_000)
    vals = Dict(
        μ[1, 0] => w, μ[0, 1] => n + w, M[0, 2] => M02, M[1, 1] => M11,
        M[0, 3] => M03, M[1, 2] => M12, M[1, 3] => M13
    )
    closed_M14 = value(substitute(get_closure(closed_eqs)[M[1, 4]], vals; fold = Val(true)))
    @test closed_M14 ≈ M14
end

closed_eqs = moment_closure(sys, "conditional derivative matching", binary_vars)
expr1 = get_closure(closed_eqs)[M[1, 3]]
expr2 = μ[1, 0] * (M[1, 1] + μ[0, 1] * μ[1, 0])^-3 * (M[1, 2] + M[0, 2] * μ[1, 0] + μ[1, 0] * μ[0, 1]^2 + 2 * M[1, 1] * μ[0, 1])^3 -
    M[0, 3] * μ[1, 0] - 3 * M[1, 1] * μ[0, 1]^2 - 3 * M[1, 2] * μ[0, 1] - μ[1, 0] * μ[0, 1]^3 - 3 * M[0, 2] * μ[0, 1] * μ[1, 0]
@test symeq(expr1, expr2)

# conditional closures need m_order > no. of binary species
rn_two = @reaction_network begin
    @species G1(t) G2(t) X(t)
    k, G1 + X --> G1 + 2X
    d, X --> 0
end
for m in (1, 2), closure in ("conditional gaussian", "conditional derivative matching")
    @test_throws ArgumentError moment_closure(generate_raw_moment_eqs(rn_two, m), closure, [1, 2])
end
@test moment_closure(generate_raw_moment_eqs(rn_two, 3), "conditional derivative matching", [1, 2]) isa MomentClosure.ClosedMomentEquations
