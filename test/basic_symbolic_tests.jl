using MomentClosure
using MomentClosure: define_μ, define_M, polynomial_propensities
using Symbolics: value, expand, substitute
using Catalyst
using Test

iv = default_t()
μ = define_μ(3, 3, iv)
@test μ[(0, 0, 0)] == 1
@test string(μ[(2, 1, 0)]) == "μ₂₁₀(t)"
@test string(μ[(0, 0, 3)]) == "μ₀₀₃(t)"
M = define_M(3, 3, iv)
@test M[(1, 0, 0)] == 0
@test string(M[1, 0, 2]) == "M₁₀₂(t)"
# ensure index separation for higher-order moments
μ = define_μ(2, 12, iv)
M = define_M(2, 12, iv)
@test string(μ[(1, 10)]) == "μ₁_₁₀(t)" # μ₁₁₀ would be ambiguous
@test string(μ[(11, 0)]) == "μ₁₁_₀(t)"
@test string(M[(1, 10)]) == "M₁_₁₀(t)"
@test string(define_M(3, 13, iv)[(0, 12, 1)]) == "M₀_₁₂_₁(t)"
@test length(μ) == length(M) == 91
μ_vars = filter(m -> !(value(m) isa Number), collect(values(μ)))
M_vars = filter(m -> !(value(m) isa Number), collect(values(M)))
@test length(μ_vars) == 90 && length(M_vars) == 88
@test μ[(0, 0)] == M[(0, 0)] == 1 && M[(1, 0)] == M[(0, 1)] == 0
@test allunique(string.(μ_vars)) && allunique(string.(M_vars))
for ms in (μ, M)
    @test isequal(substitute(ms[(1, 10)] + ms[(11, 0)], Dict(ms[(1, 10)] => 0)), ms[(11, 0)])
end
@test isequal(define_μ(2, 4, iv)[(1, 2)], μ[(1, 2)]) && isequal(define_M(2, 4, iv)[(1, 2)], M[(1, 2)])

@variables t x(t) y(t)
@parameters c
t = value(t); x = value(x); y = value(y); c = value(c)
smap = Dict([x => 1, y => 2])

expr = x * y + y^2
fcs, pwrs, mpwr = polynomial_propensities([expr], smap)
@test fcs[1] == [1.0, 1.0] && mpwr == 2 &&
    (pwrs[1] == [[1, 1], [0, 2]] || pwrs[1] == [[0, 2], [1, 1]])

expr = expand(x * (x^2 + y) / (c + 2))
fcs, pwrs, mpwr = polynomial_propensities([expr], smap)
@test mpwr == 3 &&
    all(isequal.(fcs[1], [1 / (2 + c), 1 / (2 + c)])) &&
    (pwrs[1] == [[3, 0], [1, 1]] || pwrs[1] == [[1, 1], [3, 0]])

expr = c^2 * x + y / c
fcs, pwrs, mpwr = polynomial_propensities([expr], smap)
@test mpwr == 1 &&
    (all(isequal.(fcs[1], [1 / c, c^2])) || all(isequal.(fcs[1], [c^2, 1 / c]))) &&
    (pwrs[1] == [[0, 1], [1, 0]] || pwrs[1] == [[1, 0], [0, 1]])

expr = x / (y + 1)
@test_throws ErrorException polynomial_propensities([expr], smap)
