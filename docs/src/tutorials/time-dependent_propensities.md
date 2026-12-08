# [Time-dependent Propensity Functions](@id time-dependent-propensities)

Here we consider an example of using time-dependent propensities in modelling chemical reaction networks using MomentClosure and DifferentialEquations. Following [Schnoerr et al. (2015)](https://doi.org/10.1063/1.4934990), we modify the Brusselator introduced earlier to include entrainment:
```math
\begin{align*}
2X + Y &\stackrel{c_1}{\rightarrow} 3X, \\
X &\stackrel{c_2(t)}{\rightarrow} Y, \\
∅ &\underset{c_4}{\stackrel{c_3}{\rightleftharpoons}} X.
\end{align*}
```
The rate constant of the second reaction is now a sinusoidal function of time:
```math
\begin{align*}
    c_2(t) &= c_2^0\left(1+\frac{1}{2}\sin(\omega t) \right), \quad \text{if} \; t \leq \tau, \\
    c_2(t) &= c_2^0, \quad \; \text{if} \; t > \tau,
\end{align*}
```
where $c_2^0$ is a fixed value and the sinusoidal modulation with frequency $\omega$ is switched off after a certain time $\tau$. We can define the model and generate the corresponding moment equations as follows:
```@example time_dependent
using Catalyst, MomentClosure, Latexify

rn = @reaction_network begin
  @combinatoric_ratelaws false
  @parameters c₁ c₂ c₃ c₄ Ω ω τ
  (c₁/Ω^2), 2X + Y → 3X
  (c₂*(1+0.5*sin(ω*(t<τ)*t))), X → Y
  (c₃*Ω, c₄), 0 ↔ X
end

raw_eqs = generate_raw_moment_eqs(rn, 2)
latexify(raw_eqs)
latexify(raw_eqs; env = :aligned) # hide
```
We can now easily close the moment equations using normal closure and solve the resulting system of ODEs:
```@example time_dependent
using OrdinaryDiffEqTsit5, Plots

closed_raw_eqs = moment_closure(raw_eqs, "normal")

# parameter values
pmap = [:c₁ => 0.9, :c₂ => 2., :c₃ => 1., :c₄ => 1., :Ω => 5., :ω => 1., :τ => 40.]

# initial molecule numbers
u0map = [:X => 1., :Y => 1.]

# time interval to solve on
tspan = (0., 100.)

# convert the closed raw moment equations into a DifferentialEquations ODEProblem
oprob = ODEProblem(closed_raw_eqs, u0map, tspan, pmap)

# solve using Tsit5 solver
sol = solve(oprob, Tsit5(), saveat=0.2)
X, Y = species(rn)
plot(sol, idxs=[raw_moment(X), raw_moment(Y)], lw=2)
```

It would be great to compare our results to the true dynamics. Using DifferentialEquations, we can run a modified SSA taking into account the time-dependent propensity functions ([`VariableRateJump`s](https://docs.sciml.ai/JumpProcesses/stable/api/#JumpProcesses.VariableRateJump)). Following the [Catalyst tutorials](https://docs.sciml.ai/Catalyst/stable/model_simulation/simulation_introduction/#simulation_intro_jumps_variableratejumps), we create a `JumpProblem` as follows:
```@example time_dependent
using JumpProcesses

jprob = JumpProblem(rn, u0map, tspan, pmap; aggregator=Direct())
nothing # hide
```
Note that now we have to provide an ODE solver to `solve` in order to integrate over the time-dependent propensities. 

Finally, we can define a corresponding `EnsembleProblem` to simulate multiple SSA trajectories. However, the `saveat` argument does not work with VariableRateJumps ([a known bug](https://github.com/SciML/DifferentialEquations.jl/issues/733)): without it, the solution is saved at each reaction event, in turn generating large data arrays that can get extremely memory-intensive when many trajectories are considered. Our workaround is to simply [modify the `output_func` in `EnsembleProblem`](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Building-a-Problem) so that each SSA trajectory is saved to the output array only at the specified timepoints (albeit a lot of garbage collection must be done):
```@setup time_dependent
include(joinpath(pkgdir(MomentClosure), "docs", "tutorial_data.jl"))
```
```@example time_dependent
# timestep at which the solution data is saved
dt = 0.2
# the corresponding time iterator (0:0.2:100 in our case)
ts = tspan[1]:dt:tspan[2]
# save data for each trajectory only at the specified timepoints (interpolating the ODESolution)
fout = (sol, i) -> (sol(ts), false)
ensembleprob  = EnsembleProblem(jprob, output_func=fout)

# simulate 10000 SSA trajectories (can get very slow...)
ntraj = 10000
ntraj = DOCS_FULL ? ntraj : 10 # hide
sol_SSA = solve(ensembleprob, Tsit5(), trajectories=ntraj)
nothing # hide
```
Finally, we can compute the mean SSA trajectories and compare to the moment closure estimates:
```@example time_dependent
using SciMLBase.EnsembleAnalysis

means_SSA = timeseries_steps_mean(sol_SSA)
means_SSA = docs_data("time_dependent_ssa_means", means_SSA) # hide
plot!(means_SSA.t, [means_SSA[1,:], means_SSA[2,:]], lw=1.5, labels=["SSA ⟨X⟩" "SSA ⟨Y⟩"], linestyle=:dash,
      linecolor=[1 2], background_color_legend=nothing, legend=:bottomright)
```
