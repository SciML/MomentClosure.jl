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

# check single species handling
prob_1 = ODEProblem((du, u, p, t) -> du .= 0, [0.0], (0.0, 1.0))
ens_1 = EnsembleProblem(prob_1, prob_func = (prob, ctx) -> remake(prob, u0 = [2.0 * ctx.sim_id]))
sol_1 = solve(ens_1, Tsit5(), saveat = 1.0, trajectories = 2)
for f in (get_raw_moments, get_central_moments, get_cumulants)
    ref = f(sol_1, 2)
    est = f(sol_1, 2, naive = false)
    @test all(isapprox(est[i], ref[i]) for i in keys(ref))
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

# initial distribution with mass 1/2 at 0 and 2:
# M₁ = 0, M₂ = 1, M₃ = 0, M₄ = 1,
# κ₁ = mean = 1, κ₂ = 1, κ₃ = 0, κ₄ = M₄ - 3M₂² = -2
sol_FSP = fsp_solution([0.5, 0.0, 0.5])
central = get_moments_FSP(sol_FSP, 4, "central")
cumulants = get_moments_FSP(sol_FSP, 4, "cumulant")
@test [central[(i,)][end] for i in 1:4] ≈ [0, 1, 0, 1] atol = 1.0e-12
@test [cumulants[(i,)][end] for i in 1:4] ≈ [1, 1, 0, -2] atol = 1.0e-12
@test_throws ArgumentError get_moments_FSP(sol_FSP, 2, "mixed")

# check for overflow
P = zeros(2000); P[end] = 1.0
@test get_moments_FSP(fsp_solution(P), 6, "raw")[(6,)][end] ≈ 1999.0^6
