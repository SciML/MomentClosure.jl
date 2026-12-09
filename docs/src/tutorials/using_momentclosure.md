# [Using MomentClosure](@id main_tutorial)

This tutorial is an introduction to using MomentClosure to define chemical reaction network models, generate the corresponding moment equations, apply moment closure approximations and finally solve the resulting system of ODEs. To demonstrate this functionality, we will consider a specific case of an oscillatory chemical system known as the Brusselator, characterised by the reactions
```math
\begin{align*}
2X + Y &\stackrel{c_1}{\rightarrow} 3X, \\
X &\stackrel{c_2}{\rightarrow} Y, \\
∅ &\underset{c_4}{\stackrel{c_3}{\rightleftharpoons}} X.
\end{align*}
```
We have chosen this particular model to start with as it has been studied with different moment closures before by [Schnoerr et al. (2015)](https://doi.org/10.1063/1.4934990) and so it is useful as a reference point. The plots of moment trajectories we obtain in this tutorial fully reproduce some of the figures published in the paper, hence (partially) proving the validity of our implementation.

The terminology and the notation used throughout is consistent with the **Theory** section of the docs and we advise giving it a skim-through.

## Model Initialisation

[Catalyst.jl](https://github.com/SciML/Catalyst.jl) provides a comprehensive interface to modelling chemical reaction networks in Julia and can be used to construct models fully compatible with MomentClosure. For more details on how to do so we recommend reading [Catalyst's tutorial](https://docs.sciml.ai/Catalyst/stable/introduction_to_catalyst/introduction_to_catalyst/). This way, the Brusselator can be defined as:
```@example main
using Catalyst
rn = @reaction_network begin
  # ignore the factorial scaling of mass-action propensities
  @combinatoric_ratelaws false
  # including system-size parameter Ω
  @parameters c₁ c₂ c₃ c₄ Ω
  (c₁/Ω^2), 2X + Y → 3X
  (c₂), X → Y
  (c₃*Ω, c₄), 0 ↔ X
end
```
The option `@combinatoric_ratelaws false` removes the factorial scaling factors which [Catalyst adds to mass-action reactions](https://docs.sciml.ai/Catalyst/stable/introduction_to_catalyst/introduction_to_catalyst/#introduction_to_catalyst_ratelaws). MomentClosure and Catalyst's conversions to other model types follow this setting by default, and it can be overridden with the `combinatoric_ratelaws` keyword argument. The returned `rn` is an instance of [`Catalyst.ReactionSystem`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.ReactionSystem). The net stoichiometry matrix and an array of the corresponding propensities, if needed, can be extracted directly from the model using [`Catalyst.netstoichmat`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.netstoichmat) and MomentClosure function [`propensities`](@ref) respectively.

Note that MomentClosure also supports systems containing geometrically distributed reaction products that can be defined [using Catalyst](https://docs.sciml.ai/Catalyst/stable/model_creation/parametric_stoichiometry/)—see [this tutorial](@ref geometric-and-conditional) for more details.

## Generating Moment Equations

We can now obtain the moment equations. The system follows the law of mass action, i.e., all propensity functions are polynomials in molecule numbers $X(t)$ and $Y(t)$, and so we can generate either *raw* or *central* moment equations, as described in the **Theory** section on [moment expansion](@ref moment_expansion_CME).

#### Raw Moment Equations

Let's start with the raw moment equations which we choose to generate up to second order ($m=2$):
```@example main
using MomentClosure
raw_eqs = generate_raw_moment_eqs(rn, 2)
nothing # hide
```
The function [`generate_raw_moment_eqs`](@ref) returns an instance of [`RawMomentEquations`](@ref MomentClosure.RawMomentEquations) that contains a [`ModelingToolkit.System`](https://docs.sciml.ai/ModelingToolkit/stable/API/System/) composed of all the moment equations (accessed by `get_odes(raw_eqs)`).

We can use [Latexify](https://github.com/korsbo/Latexify.jl) to look at the generated moment equations:
```@example main
using Latexify
latexify(raw_eqs)
latexify(raw_eqs; env = :aligned) # hide
```
Here $\langle \cdot \rangle$ denotes the expectation, and the time dependence of the moments is left implicit. The variables of the moment equations are named by the exponents of the species: the raw moment $\langle X^i Y^j \rangle$ is the variable $\mu_{ij}$, so that $\langle X^2 Y \rangle$ is `μ₂₁`. The order of the indices ($X$ first and $Y$ second) is the order in which the species appear within the [`Catalyst.@reaction_network`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.@reaction_network) macro. This can be checked using the [`Catalyst.speciesmap`](https://docs.sciml.ai/Catalyst/stable/api/core_api/#Catalyst.speciesmap) function:
```@example main
speciesmap(raw_eqs)
```
The moment equations can also be printed with these variable names by passing `notation = "multi-index"`. Adding `definitions = true` defines the notation in the last line:
```@example main
latexify(raw_eqs; notation = "multi-index", definitions = true)
latexify(raw_eqs; notation = "multi-index", definitions = true, env = :aligned) # hide
```

Coming back to the generated moment equations, we observe that they depend on higher-order moments. For example, the ODE for $\langle Y^2 \rangle$ depends on the third-order moments $\langle X Y^2 \rangle$ and $\langle X^2 Y \rangle$ and the fourth-order moment $\langle X^2 Y^2 \rangle$. Consider the general case of [raw moment equations](@ref raw_moment_eqs): if a network involves reactions that are polynomials (in molecule numbers) of *at most* order $k$, then its $m^{\text{th}}$ order moment equations will depend on moments up to order $m+k-1$. Hence the relationship seen above is expected as the Brusselator involves a trimolecular reaction whose corresponding propensity function is a third order polynomial in $X(t)$ and $Y(t)$. The number denoting the highest order of moments encountered in the generated [`RawMomentEquations`](@ref MomentClosure.RawMomentEquations) can also be accessed as `raw_eqs.q_order` (returning `4` in this case).

#### Central Moment Equations

The corresponding central moment equations can also be easily generated:
```@example main
central_eqs = generate_central_moment_eqs(rn, 2)
nothing # hide
```
Note that in case of non-polynomial propensity functions the [Taylor expansion order $q$](@ref central_moment_eqs) must also be specified, see the [P53 system example](P53_system_example.md) for more details. Luckily, the Brusselator contains only mass-action reactions and hence $q$ is automatically determined by the highest order (polynomial) propensity. The function [`generate_central_moment_eqs`](@ref) returns an instance of [`CentralMomentEquations`](@ref MomentClosure.CentralMomentEquations). As before, we can visualise the central moment equations:
```@example main
latexify(central_eqs)
latexify(central_eqs; env = :aligned) # hide
```
Unfortunately, central moment equations often take a visually painful form. Note that the first two ODEs, as before, indicate the means, and the central moments are denoted as
```math
M_{X^i,Y^j} = \langle (X - \langle X \rangle)^i (Y - \langle Y \rangle)^j \rangle.
```
The corresponding variables are named $M_{ij}$, in the same way as the raw moments.

## Applying Moment Closure

As observed above, the moment equations of the Brusselator are coupled and depend on higher order moments—we have an infinite hierarchy of ODEs in our hands which cannot be solved directly and requires approximate treatment. One way of approaching the problem is to apply moment closure approximations (MAs), in which higher order moments are expressed as functions of lower order moments, thus effectively truncating the hierarchy and enabling a numerical solution. A variety of MAs have been proposed in literature and are implemented in MomentClosure.jl, see the **Theory** [section on MAs](@ref moment_closure_approximations) for more details.

Let's apply [normal closure](@ref normal_closure) to the raw moment equations `raw_eqs` we have generated earlier using [`moment_closure`](@ref) function:
```@example main
closed_raw_eqs = moment_closure(raw_eqs, "normal")
nothing # hide
```
The function returns [`ClosedMomentEquations`](@ref MomentClosure.ClosedMomentEquations) that consists of both the [`ModelingToolkit.System`](https://docs.sciml.ai/ModelingToolkit/stable/API/System/) containing all closed moment equations as well as the specific closure functions for each higher order raw moments. We can use Latexify again to look at the closed ODEs:
```@example main
latexify(closed_raw_eqs)
latexify(closed_raw_eqs; env = :aligned) # hide
```
The closure functions can also be displayed by adding `:closure` argument:
```@example main
latexify(closed_raw_eqs, :closure)
latexify(closed_raw_eqs, :closure; env = :aligned) # hide
```
Similarly, we can close central moment equations using
```@example main
closed_central_eqs = moment_closure(central_eqs, "normal")
nothing # hide
```
and print out the corresponding closure functions:
```@example main
latexify(closed_central_eqs, :closure)
latexify(closed_central_eqs, :closure; env = :aligned) # hide
```
Higher order central moments under normal closure take a rather simple form compared to their raw moment equivalents. That can be expected due to the relationship between central moments and cumulants, on which [the closure is based](@ref normal_closure).

## Solving Moment Equations

The closed moment equations can be solved numerically using [DifferentialEquations.jl](https://github.com/SciML/DifferentialEquations.jl/) that provides a variety of highly-efficient solvers and analysis tools. In order to do so, first we need to specify the values of all system parameters, the initial condition and the timespan to solve over. Then the [`ModelingToolkit.System`](https://docs.sciml.ai/ModelingToolkit/stable/API/System/) corresponding to the moment equations can be [directly converted](https://docs.sciml.ai/ModelingToolkit/stable/#Compatible-Numerical-Solvers-1) into an [`ODEProblem`](@ref MomentClosure.ODEProblem) that can finally be solved. Let's go through the procedure step-by-step for the closed raw moment equations (`closed_raw_eqs`). Most of what is covered below is based on [on Catalyst's introductory tutorial](https://docs.sciml.ai/Catalyst/stable/introduction_to_catalyst/introduction_to_catalyst/#Stochastic-simulation-algorithms-(SSAs)-for-stochastic-chemical-kinetics).

We start with the parameters. Note that the internal parameter ordering [can vary](https://docs.sciml.ai/ModelingToolkit/stable/basics/FAQ/#Why-are-my-parameters-some-obscure-object?), and we need to build a mapping from the symbolic parameters to their respective numerical values. This can be done as:
```@example main
pmap = [:c₁ => 0.9, :c₂ => 2, :c₃ => 1, :c₄ => 1, :Ω => 100]
nothing # hide
```
The next ingredient, the time interval to solve on, can be specified simply as:
```@example main
tspan = (0., 100.)
nothing # hide
```
Lastly, we can specify the initial condition. Usually, when working with moment equations, we consider *deterministic* initial conditions so that the molecule numbers at initial time take the specified integer values with probability one. We can define the initial molecule numbers as $X(t=0) = X_0$ and $Y(t=0) = Y_0$. Probability one implies that initially the means will be equal to the molecule numbers, i.e., $\langle X(t=0) \rangle = X_0$ and $\langle Y(t=0) \rangle = Y_0$, whereas all higher order raw moments will be products of the corresponding powers of the means, e.g., $\langle X(t=0)^2 Y(t=0) \rangle = X_0^2 Y_0$. Such variable mapping under deterministic initial conditions is done automatically by default when the initial molecule numbers are passed to the [`ODEProblem`](@ref MomentClosure.ODEProblem) constructor:
```@example main
# initial molecule numbers
u0map = [:X => 1, :Y => 1]
# create the ODEProblem
oprob = ODEProblem(closed_raw_eqs, u0map, tspan, pmap)
nothing # hide
```
Finally, we have everything we need to solve the raw moment equations which can be done using any ODE solver [implemented within DifferentialEquations.jl](https://docs.sciml.ai/Catalyst/stable/model_simulation/simulation_introduction/#simulation_intro_solver_options). We choose the commonly used `Tsit5()` solver and then [plot](https://docs.sciml.ai/DiffEqDocs/stable/basics/plot/#plot) the obtained mean molecule numbers:
```@example main
# loading only the solver-specific library (faster)
using OrdinaryDiffEqTsit5
sol = solve(oprob, Tsit5(), saveat=0.1)

using Plots
X, Y = species(rn)
plot(sol, idxs=[raw_moment(X), raw_moment(Y)], lw=2)
```
Moments can be accessed by species with [`raw_moment`](@ref) and [`central_moment`](@ref). For example, the variance of $X$ in terms of the moment variables is given by:
```@example main
central_moment(closed_raw_eqs, X^2)
```
Without the moment equations passed explicitly, these functions return a reference that can be used to index the ODE solution (and label plots):
```@example main
var_X = sol[central_moment(X^2)]
var_X[end] # variance of X at the last timepoint
```
A moment above the expansion order is replaced by its closure function. For example, looking up $\langle X^2 Y \rangle$ returns its normal closure, which can be printed with `latexify`:
```@example main
latexify(closed_raw_eqs, X^2 * Y)
latexify(closed_raw_eqs, X^2 * Y; env = :aligned) # hide
```
All moments up to the order of the moment equations that involve only the selected species are returned by [`moments`](@ref), or by [`raw_moments`](@ref) and [`central_moments`](@ref) for a given moment type. Selecting several species also includes their mixed moments:
```@example main
moments(closed_raw_eqs, [X, Y])
```
The mean and variance of $X$ are given by:
```@example main
central_moments(closed_raw_eqs, X)
```

In the plot above, the obtained moment dynamics show damped oscillations which is the expected averaged behaviour of the Brusselator in a vast swathe of parameter space [^1]. However, to establish more clearly how well a second order moment expansion with normal moment closure performs for this system and this specific set of parameters, we can compare the resulting moment trajectories to the true moment estimates obtained using [Gillespie's Stochastic Simulation Algorithm (SSA)](https://en.wikipedia.org/wiki/Gillespie_algorithm).

## Stochastic Simulation

To run the SSA for a given reaction network, we build a [JumpProcesses](https://github.com/SciML/JumpProcesses.jl)  [`JumpProblem`](https://docs.sciml.ai/JumpProcesses/stable/jump_types/#defining_jump_problem) using Gillespie's `Direct` method. Note that other SSA variants are also available, see the [documentation](https://docs.sciml.ai/JumpProcesses/stable/jump_types/#Jump-Aggregators-for-Exact-Simulation). Moreover, in order to run many realisations of the jump process, we define a corresponding [`EnsembleProblem`](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#ensemble). All of this can be done as follows:
```@setup main
include(joinpath(pkgdir(MomentClosure), "docs", "tutorial_data.jl"))
```
```@example main
using JumpProcesses

# create a JumpProblem (same initial condition and parameters as defined earlier):
# specify Gillespie's Direct Method as the solver and set save_positions to
# (false, false) as otherwise time of each reaction occurrence would be saved
# (complicating moment estimates)
jprob = JumpProblem(rn, u0map, tspan, pmap; aggregator=Direct(), save_positions=(false, false))

# define an EnsembleProblem to simulate multiple trajectories
ensembleprob = EnsembleProblem(jprob)

# simulate 10000 SSA trajectories
ntraj = 10000
ntraj = DOCS_FULL ? ntraj : 10 # hide
sol_SSA = solve(ensembleprob, SSAStepper(), saveat=0.1, trajectories=ntraj)
nothing # hide
```
Now we use the DifferentialEquations [ensemble statistics tools](https://docs.sciml.ai/DiffEqDocs/stable/features/ensemble/#Analyzing-an-Ensemble-Experiment) to calculate the SSA mean values and plot them:
```@example main
using SciMLBase.EnsembleAnalysis

means_SSA = timeseries_steps_mean(sol_SSA)
means_SSA = docs_data("brusselator_ssa_means", means_SSA) # hide
plot!(means_SSA, lw=2, labels=["SSA ⟨X⟩" "SSA ⟨Y⟩"], linestyle=:dash,
      linecolor=[1 2], background_color_legend=nothing, legend=:bottomright)
```

The comparison to the SSA reveals that the second-order moment expansion using normal closure captures the correct qualitative behaviour of the Brusselator and provides reasonably accurate moment estimates given this particular parameter set. Note, however, that moment closure approximations can lead to unphysical results and suffer from numerical instabilities, please see the [Common Issues tutorial](common_issues.md) for more details.

## References

[^1]: D. Schnoerr, G. Sanguinetti, and R. Grima, "Comparison of different moment-closure approximations for stochastic chemical kinetics", The Journal of Chemical Physics 143, 185101 (2015). [https://doi.org/10.1063/1.4934990](https://doi.org/10.1063/1.4934990)
