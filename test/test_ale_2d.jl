# Moving-mesh (ALE) ECAV: regression values cross-checked against the Python prototypes
# (`ecav2d.py`, `cl1_2d.py`) that the implementation was ported from.

@testsnippet ALE2D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "ale_2d_dgsem")
end

@testitem "ALE 2D: elixir_euler_ecav_ale_density_wave.jl" setup=[Setup, ALE2D] tags=[:ale] begin
    trixi_include(@__MODULE__, joinpath(EXAMPLES_DIR, "elixir_euler_ecav_ale_density_wave.jl"))
    # Python prototype (ecav2d.py, CK45, cfl 0.2): L2(rho) = 4.010357493016e-3 after 379 steps
    @test l2_rho≈4.010357493016e-3 rtol=1e-8
    @test length(analysis_callback.affect!.history) > 0
    h = analysis_callback.affect!.history
    @test maximum(abs(e.budget_residual) for e in h) < 1e-12   # semi-discrete entropy budget
    @test minimum(e.min_margin for e in h) > -1e-12            # cell entropy inequality
    # no type instabilities in the right-hand side
    du = similar(sol.u[end])
    rhs_ale!(du, sol.u[end], semi, sol.t[end])
    @test (@allocated rhs_ale!(du, sol.u[end], semi, sol.t[end])) < 1_000_000
end

@testitem "ALE 2D: elixir_navierstokes_ecav_ale_free_stream.jl" setup=[Setup, ALE2D] tags=[:ale] begin
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR, "elixir_navierstokes_ecav_ale_free_stream.jl");
                  tspan = (0.3, 0.32))
    @test err < 1e-11                                   # uniform flow preserved (discrete GCL)
    @test maximum(e.max_eps for e in analysis_callback.affect!.history) == 0
end

@testitem "ALE 2D: CL1 Navier-Stokes, 300 steps" setup=[Setup, ALE2D] tags=[:ale] begin
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR, "elixir_navierstokes_ecav_ale_naca0012_cl1.jl");
                  case = 2, T0 = 0.0, tspan = (0.0, 2.0), sol = nothing)
    integrator = init(ode, CarpenterKennedy2N54(williamson_condition = false);
                      dt = 1.0, ode_default_options()...,
                      callback = CallbackSet(stepsize_callback, loads_callback),
                      adaptive = false)
    for _ in 1:300
        step!(integrator)
    end
    t, Fx, Fy, M, max_eps = cl1_loads.history[end]
    # Python prototype (cl1_2d.py) after 300 steps from the free stream at t = 0
    @test t≈2.0548972065e-02 rtol=1e-9
    @test Fx≈4.510852158963e-01 rtol=1e-9
    @test Fy≈-1.322522897399e-02 rtol=1e-6
    @test M≈-1.193799563539e-01 rtol=1e-9
    @test max_eps≈1.289026e-03 rtol=1e-4
end
