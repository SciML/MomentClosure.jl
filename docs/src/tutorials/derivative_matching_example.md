# [Derivative Matching Example](@id derivative-matching-example)

In this example, we aim to reproduce a number of results from the original [derivative matching](@ref derivative_matching) paper by Singh and Hespanha [^1]. We consider the bimolecular reaction system given by:
```math
\begin{align*}
X_1 &\stackrel{c_1}{\rightarrow} 2X_1 + X_2, \\
X_1 + X_2&\stackrel{c_2}{\rightarrow} X_2.
\end{align*}
```
The reaction network and its parameters can be defined as follows:
```@example derivative_matching
using Catalyst

rn = @reaction_network begin
    @parameters c₁ c₂
    (c₁), x₁ → 2x₁+x₂
    (c₂), x₁+x₂ → x₂
end

# parameter values
pmap = [:c₁ => 1.0, :c₂ => 1.0]
# initial conditions
u0map = [:x₁ => 20, :x₂ => 10]
# time interval to solve on
tspan = (0., 0.5)
nothing # hide
```
We are interested in extracting the time-evolution of a specific third order cumulant, $κ_{03}$, using second and third order moment expansions with derivative matching, and comparing the obtained estimates to the SSA prediction.

Let's start with a second order moment expansion and print out the third-order moment closure functions obtained with derivative matching:
```@example derivative_matching
using MomentClosure, Latexify

eqs2 = generate_raw_moment_eqs(rn, 2)
dm2_eqs = moment_closure(eqs2, "derivative matching")
latexify(dm2_eqs, :closure, print_all=true)
latexify(dm2_eqs, :closure, print_all=true; env = :aligned) # hide
```
Note that all closure functions are consistent with the ones shown in Table II of [^1]. We can then move on to solving the generated system of moment ODEs:
```@example derivative_matching
using OrdinaryDiffEqTsit5

oprob = ODEProblem(dm2_eqs, u0map, tspan, pmap)
dm2_sol = solve(oprob, Tsit5(), saveat=0.01)
nothing # hide
```
Now the question is how can we extract the time evolution of the cumulant $\kappa_{03}$. Firstly, note that using the standard moment relationships it can be expressed in terms of raw moments as:
```math
\begin{align*}
\kappa_{03} = 2 \mu_{01}^3 - 3\mu_{02}\mu_{01} + \mu_{03}
\end{align*}
```
As we were solving for moments up to second order, we do not have any direct information on the third order moment $\mu_{03}$. Nevertheless, we can manually approximate it using the corresponding closure function given above, i.e., $\mu_{03} = \mu_{01}^{-3} \mu_{02}^{3}$. The time trajectories of $\mu_{01}$ and $\mu_{02}$ can be extracted from `dm2_sol` and their order in the array can be checked with:
```@example derivative_matching
unknowns(dm2_eqs.odes)
```
Finally, we can combine all the steps to obtain the $\kappa_{03}$ estimate:
```@example derivative_matching
μ₀₁ = dm2_sol[2, :]
μ₀₂ = dm2_sol[5, :]
μ₀₃ = (μ₀₁ .^(-3)) .* (μ₀₂ .^3)
dm2_κ₀₃ = 2 .* μ₀₁ .^3 .- 3 .* μ₀₂ .* μ₀₁ .+ μ₀₃
nothing # hide
```
Next we consider a third order moment expansion:
```@example derivative_matching
eqs3 = generate_raw_moment_eqs(rn, 3)
dm3_eqs = moment_closure(eqs3, "derivative matching")
latexify(dm3_eqs, :closure, print_all=true)
latexify(dm3_eqs, :closure, print_all=true; env = :aligned) # hide
```
As expected, the closure functions agree with those given in Table III of [^1]. We again check the order of variables
```@example derivative_matching
unknowns(dm3_eqs.odes)
```
and solve the moment equations, computing the required cumulant:
```@example derivative_matching
oprob = ODEProblem(dm3_eqs, u0map, tspan, pmap)
dm3_sol = solve(oprob, Tsit5(), saveat=0.01, abstol=1e-8, reltol=1e-8)

μ₀₁ = dm3_sol[2,:]
μ₀₂ = dm3_sol[5,:]
μ₀₃ = dm3_sol[9,:]
dm3_κ₀₃ = 2 .* μ₀₁ .^ 3 - 3 .* μ₀₂ .* μ₀₁ .+ μ₀₃
nothing # hide
```
Note that we could have also obtained $\kappa_{03}$ estimate in an easier way by using central moment equations, as third order central moments are equal to the corresponding third order cumulants:
```@example derivative_matching
central_eqs3 = generate_central_moment_eqs(rn, 3)
dm3_central_eqs = moment_closure(central_eqs3, "derivative matching")

oprob = ODEProblem(dm3_central_eqs, u0map, tspan, pmap)
dm3_central_sol = solve(oprob, Tsit5(), saveat=0.01, abstol=1e-8, reltol=1e-8)

# check that the two estimates are equivalent
dm3_κ₀₃ ≈ dm3_central_sol[9,:]
```
The last ingredient we need for a proper comparison between the second and third order moment expansions is a reference value predicted by the SSA. We can simulate $10^5$ SSA trajectories as follows:
```@setup derivative_matching
include(joinpath(pkgdir(MomentClosure), "docs", "tutorial_data.jl"))
```
```@example derivative_matching
using JumpProcesses

jprob = JumpProblem(rn, u0map, tspan, pmap; aggregator=Direct(), save_positions=(false, false))

ensembleprob  = EnsembleProblem(jprob)
ntraj = 100000
ntraj = DOCS_FULL ? ntraj : 10 # hide
sol_SSA = solve(ensembleprob, SSAStepper(), saveat=0.01, trajectories=ntraj)
nothing # hide
```
The time evolution of $\kappa_{03}$ can be extracted from SSA data using the [`get_cumulants`](@ref) function:
```@example derivative_matching
ssa_κ₀₃ = get_cumulants(sol_SSA, 3)[0, 3]
ssa_κ₀₃ = docs_data("dm_ssa_kappa03", ssa_κ₀₃) # hide
nothing # hide
```
Finally, we plot the results:
```@example derivative_matching
using Plots, LaTeXStrings

plot(dm2_sol.t, dm2_κ₀₃, lw=2, label="2nd order DM")
plot!(dm2_sol.t, dm3_κ₀₃, lw=2, label="3rd order DM")
plot!(dm2_sol.t, ssa_κ₀₃, lw=2, label="SSA")
plot!(ylabel=L"\kappa_{03}", xlabel=L"t", guidefontsize=14, legend=:bottomright)
```

We observe that the third order moment truncation using derivative matching performs significantly better than the second order truncation, accurately matching the true SSA prediction (consistent with the figure in [^1]).

It is also interesting to note that the closure functions of third order moments obtained using [derivative matching](@ref derivative_matching) and [log-normal](@ref log-normal_closure) closures are equivalent. We can see that it is indeed the case by printing out the log-normal closure functions
```@example derivative_matching
ln2_eqs = moment_closure(eqs2, "log-normal")
latexify(ln2_eqs, :closure, print_all=true)
latexify(ln2_eqs, :closure, print_all=true; env = :aligned) # hide
```
and the corresponding derivative matching functions obtained previously:
```@example derivative_matching
latexify(dm2_eqs, :closure, print_all=true)
latexify(dm2_eqs, :closure, print_all=true; env = :aligned) # hide
```
However, the equivalence holds only for third order moments. For example, the closure functions of fourth order moments differ:
```@example derivative_matching
ln3_eqs = moment_closure(eqs3, "log-normal")
latexify(ln3_eqs, :closure, print_all=true)
latexify(ln3_eqs, :closure, print_all=true; env = :aligned) # hide
```
```@example derivative_matching
latexify(dm3_eqs, :closure, print_all=true)
latexify(dm3_eqs, :closure, print_all=true; env = :aligned) # hide
```
This difference is expected as fourth order moments using log-normal closure are expressed exclusively in terms of first and second order moments, whereas derivative matching additionally incorporates third order moment information. Singh and Hespanha [^1][^2] elaborate on this point: as there is no unique way to define higher order moment closure functions for log-normal distribution, both closures are consistent with the assumption that the population is jointly log-normally distributed. We urge the reader to consult the mentioned papers [^1][^2] and the references therein for a more complete discussion comparing the two approaches.

## References

[^1]: A.  Singh  and  J.  P.  Hespanha,  "Lognormal  Moment  Closures  for  Biochemical  Reactions", in Proceedings of the 45th IEEE Conference on Decision and Control, ISSN:0191-2216 (Dec. 2006), pp. 2063–2068. [https://doi.org/10.1109/CDC.2006.376994](https://doi.org/10.1109/CDC.2006.376994)

[^2]: A. Singh and J. P. Hespanha, "Approximate Moment Dynamics for Chemically Reacting Systems", IEEE Transactions on Automatic Control 56, 414–418 (2011). [https://doi.org/10.1109/TAC.2010.2088631](https://doi.org/10.1109/TAC.2010.2088631)
