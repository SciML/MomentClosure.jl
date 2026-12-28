using MomentClosure
using MomentClosure: gen_iter
using SciMLBase: DiscreteProblem, EnsembleProblem, ODEProblem, remake
using SciMLBase.EnsembleAnalysis, JumpProcesses, OrdinaryDiffEqTsit5
using Random, Test

# --- Moments from SSA trajectories ---

# default SIR model example from JumpProcesses
substoich = [
    [1 => 1, 2 => 1],
    [2 => 1],
]
netstoich = [
    [1 => -1, 2 => 1],
    [2 => -1, 3 => 1],
]
p = (0.1 / 1000, 0.01)
pidxs = [1, 2]
maj = MassActionJump(substoich, netstoich; param_idxs = pidxs)
u₀ = [9, 1, 0]
tspan = (0.0, 50.0)
dprob = DiscreteProblem(u₀, tspan, p)
Random.seed!(1)
jprob = JumpProblem(dprob, Direct(), maj, save_positions = (false, false))
sol = solve(EnsembleProblem(jprob), saveat = 25.0, SSAStepper(), trajectories = 200)

μ_1 = get_raw_moments(sol, 2)
μ_2 = get_raw_moments(sol, 2, naive = false, b = 3)
@test isequal(μ_1, μ_2)

M_1 = get_central_moments(sol, 2)
M_2 = get_central_moments(sol, 2, naive = false, b = 3)
@test isequal(M_1, M_2)

κ_1 = get_cumulants(sol, 2)
κ_2 = get_cumulants(sol, 2, naive = false, b = 3)
@test isequal(κ_1, κ_2)

# ensemble of constant trajectories, one per value
constant_ensemble(xs) = solve(
    EnsembleProblem(
        ODEProblem((du, u, p, t) -> du .= 0, [0.0], (0.0, 1.0)),
        prob_func = (prob, ctx) -> remake(prob, u0 = [xs[ctx.sim_id]])
    ),
    Tsit5(), trajectories = length(xs)
)

# a single species with naive = false
sol_1 = constant_ensemble([2.0, 4.0])
for f in (get_raw_moments, get_central_moments, get_cumulants)
    @test all(f(sol_1, 2, naive = false)[i] ≈ v for (i, v) in f(sol_1, 2))
end

# central moments of samples with a large mean (10⁴ ± 1)
sol_2 = constant_ensemble([1.0e4 - 1, 1.0e4 + 1])
for naive in (true, false)
    M_large = get_central_moments(sol_2, 4; naive)
    @test [M_large[(i,)][end] for i in 2:4] ≈ [1, 0, 1] atol = 1.0e-8
end

m_SSA, var_SSA = timeseries_steps_meanvar(sol)
μ = μ_1; M = M_1; κ = κ_1
inds = gen_iter(3, 1)
@test all(isapprox(μ[inds[i]], m_SSA[i, :]) for i in 1:3)

inds = [ind .* 2 for ind in inds]
@test all(isapprox(M[inds[i]], var_SSA[i, :], atol = 1.0e-2) for i in 1:3)

@test isapprox(μ[(1, 1, 0)] .- μ[(0, 1, 0)] .* μ[(1, 0, 0)], M[(1, 1, 0)])
@test isapprox(μ[(1, 0, 1)] .- μ[(1, 0, 0)] .* μ[(0, 0, 1)], M[(1, 0, 1)])

@test all(isapprox(μ[i], κ[i]) for i in gen_iter(3, 1))
@test all(isapprox(M[i], κ[i]) for i in gen_iter(3, 2))

μ_3 = get_raw_moments(sol, 3)
M_3 = get_central_moments(sol, 3)
κ_3 = get_cumulants(sol, 3)
for j in 1:3
    states = [traj.u[j] for traj in sol.u]
    @test μ_3[(2, 1, 0)][j] ≈ sum(u[1]^2 * u[2] for u in states) / length(states)
    @test μ_3[(0, 1, 2)][j] ≈ sum(u[2] * u[3]^2 for u in states) / length(states)
end
@test all(isapprox(κ_3[i], M_3[i], atol = 1.0e-8) for i in gen_iter(3, 3))

# --- Moments from the Finite State Projection (FSP) ---

fsp_solution(P) = solve(ODEProblem((du, u, p, t) -> du .= 0, P, (0.0, 1.0)), Tsit5())

# get the empirical distribution from the SSA
P = zeros(11, 11, 11)  # S, I, R ∈ 0:10
for traj in sol.u
    P[(traj.u[end] .+ 1)...] += 1 / length(sol.u)
end
sol_FSP = fsp_solution(P)
for (type, sample) in (("raw", μ_3), ("central", M_3), ("cumulant", κ_3))
    fsp = get_moments_FSP(sol_FSP, 3, type)
    @test all(isapprox(fsp[i][end], sample[i][end], atol = 1.0e-8) for i in union(gen_iter(3, 2), gen_iter(3, 3)))
end

# distribution with mass 1/2 at s and s + 2 (s = 0 and s = 10_000):
# M₁ = 0, M₂ = 1, M₃ = 0, M₄ = 1,
# κ₁ = mean = s + 1, κ₂ = 1, κ₃ = 0, κ₄ = M₄ - 3M₂² = -2
for s in (0, 10_000)
    P_s = zeros(s + 3); P_s[s + 1] = P_s[s + 3] = 0.5
    central = get_moments_FSP(fsp_solution(P_s), 4, "central")
    cumulants = get_moments_FSP(fsp_solution(P_s), 4, "cumulant")
    @test [central[(i,)][end] for i in 1:4] ≈ [0, 1, 0, 1] atol = 1.0e-8
    @test [cumulants[(i,)][end] for i in 1:4] ≈ [s + 1, 1, 0, -2] atol = 1.0e-8
end
# unequal state space sizes: mass 1/2 at (n₁, n₂) = (2, 1) and (0, 4)
P_2 = zeros(3, 5); P_2[3, 2] = P_2[1, 5] = 0.5
raw = get_moments_FSP(fsp_solution(P_2), 2, "raw")
central = get_moments_FSP(fsp_solution(P_2), 2, "central")
@test [raw[i][end] for i in [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]] ≈ [1, 2.5, 2, 1, 8.5]
@test [central[i][end] for i in [(2, 0), (1, 1), (0, 2)]] ≈ [1, -1.5, 2.25]
@test_throws ArgumentError get_moments_FSP(fsp_solution([1.0]), 2, "mixed")

# one species: no full-grid working storage (uniform distribution on 0:99_999)
sol_1D = solve(
    ODEProblem((du, u, p, t) -> du .= 0, fill(1.0e-5, 100_000), (0.0, 1.0)),
    Tsit5(), saveat = 0.05
)
@test length(sol_1D.u) == 21
get_moments_FSP(sol_1D, 4, "raw")
@test (@allocated get_moments_FSP(sol_1D, 4, "raw")) < 256 * 1024
@test get_moments_FSP(sol_1D, 4, "raw")[(1,)][end] ≈ 49_999.5

# check for overflow
P = zeros(2000); P[end] = 1.0
@test get_moments_FSP(fsp_solution(P), 6, "raw")[(6,)][end] ≈ 1999.0^6
