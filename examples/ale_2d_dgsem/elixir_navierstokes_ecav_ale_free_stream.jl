# Free-stream preservation on the moving CL1 O-grid (heave + pitch, case 2), compressible Navier-Stokes
# with ECAV: both boundaries are far field (t ∈ [0.3, 0.6] covers the peak pitch rate). With J advanced by the discrete GCL a uniform flow stays uniform
# to round-off, and the moving-mesh entropy residual makes ECAV stay off (δ_k = 0 up to round-off).
# Port of `cl1_2d.py freestream` (Python prototype).

using OrdinaryDiffEqLowStorageRK
using Trixi

trixi_include(joinpath(@__DIR__, "elixir_navierstokes_ecav_ale_naca0012_cl1.jl");
              case = 2, wall = false, tspan = (0.3, 0.6))

u_final = ale_conservative_variables(semi, sol.u[end])
u_inf = initial_condition_freestream(SVector(0.0, 0.0), 0.0, equations)
err = maximum(abs(u_final[c, i, j, a, b] - u_inf[c]) for c in 1:4, i in axes(u_final, 2),
              j in axes(u_final, 3), a in axes(u_final, 4), b in axes(u_final, 5))
println("free stream on the moving mesh, t ∈ ", tspan, ": max |u - u_inf| = ", err)
