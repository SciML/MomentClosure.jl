@setup_workload begin
    @compile_workload begin
        rn = Catalyst.@reaction_network begin
            @parameters k1 k2 k3
            k1, 0 --> X
            k2, X --> Y
            k3, X + Y --> 0
        end
        raw_eqs = generate_raw_moment_eqs(rn, 2)
        central_eqs = generate_central_moment_eqs(rn, 2)
        moment_closure(raw_eqs, "normal")
        moment_closure(central_eqs, "normal")
    end
end
