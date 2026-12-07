using MomentClosure
using MomentClosure: collect_moments, split_numeric_factor, moment_vars, expand_mod
using Symbolics: @variables, value
using ModelingToolkitBase: get_eqs
using Catalyst
using Random
using Test

t = Catalyst.default_t()
@variables x(t) y(t) z
@parameters a b k Ω
same(e1, e2) = isequal(value(e1), value(e2))

# input => collected form with respect to x and y
cases = [
    a * x + b * x => (a + b) * x,
    a * x^2 * y + b * y * x^2 => (a + b) * x^2 * y,
    sin(t) * x + sqrt(k) * x => (sin(t) + sqrt(k)) * x,  # time-dependent and non-polynomial coefficients
    a * exp(x) + b * exp(x) => (a + b) * exp(x),         # non-polynomial moment factor
    a * (x + y)^4 + b * (x + y)^4 => (a + b) * (x + y)^4, # powers of sums are not expanded
    a * x - a * x => 0,
    a + b * x => a + b * x,
    a * x / (2Ω) + b * x / (3Ω) => (3a + 2b) * x / (6Ω),
    a * x / Ω + b * x / Ω^2 => a * x / Ω + b * x / Ω^2,  # distinct denominators stay separate
    a * x^2 / y + b * x^2 / y => (a + b) * x^2 / y,      # moment-dependent denominator
    (a * x / Ω) * (y / k) + b * x * y / (Ω * k) => (a + b) * x * y / (Ω * k),
    a * x / (2Ω + 2) + b * x / (-3Ω - 3) => (3a - 2b) * x / (6(Ω + 1)),
    (-1 // 2) * a * x / Ω^2 + (1 // 2) * b * y / Ω^2 => -a * x / (2Ω^2) + b * y / (2Ω^2), # rational factors go under d
    a * x / ((1 // 2) * Ω + 3 // 4) + b * x / (2Ω + 3) => (4a + b) * x / (2Ω + 3),
    -2a * x - 4b * x => -2 * (a + 2b) * x,               # integer common factor of the coefficient
    2.0a * x + 2.0b * x => 2 * (a + b) * x,              # integer-valued floats
    2a * x + 3b * x => (2a + 3b) * x,
]

@testset "Collection of like terms" begin
    for (expr, expected) in cases
        @test same(collect_moments(expr, [x, y]), expected)
        @test same(collect_moments(expected, [x, y]), expected)
    end
    @test same(collect_moments(a * z + b * z, [z]), (a + b) * z)
end

@testset "Numeric factors of denominators" begin
    # d and q * d have the same symbolic remainder for any nonzero rational q
    Random.seed!(1)
    for d in (2x - 3y, Ω + 1, 3Ω^2 - 2x * y + 5, exp(y) - 2Ω), _ in 1:5
        q = rand((-1, 1)) * rand(1:9) // rand(1:9)
        k0, d0 = split_numeric_factor(d)
        kq, dq = split_numeric_factor(expand_mod(value(q * d)))
        @test same(dq, d0) && kq == q * k0
    end
end

@testset "Collection of moment equations" begin
    rn = @reaction_network begin
        @parameters c₁ c₂ c₃ c₄ Ω
        (c₁ / Ω^2), 2X + Y → 3X
        (c₂), X → Y
        (c₃ * Ω, c₄), 0 ↔ X
    end
    for sys in (generate_central_moment_eqs(rn, 3), moment_closure(generate_raw_moment_eqs(rn, 2), "log-normal"))
        @test all(same(collect_moments(e.rhs, moment_vars(sys)), e.rhs) for e in get_eqs(sys))
    end
end
