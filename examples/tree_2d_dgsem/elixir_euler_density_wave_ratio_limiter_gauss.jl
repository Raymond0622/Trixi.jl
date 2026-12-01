using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# Density wave with a large temperature ratio on Gauss-Legendre nodes.
#
# The Gauss face states are reconstructed from entropy variables extrapolated from
# the volume nodes. With the stock amplitude 0.98 (ρ ∈ [0.02, 1.98] at constant
# pressure, T_max/T_min ≈ 99), the extrapolated v₅ = -ρ/p can become positive,
# and `entropy2cons` fails. `RatioLimiter` blends each element towards its cell average
# until T_max/T_min along every grid line is below (P - margin)/M (≈ 1.97 for
# polydeg = 3, margin = 0.1), which guarantees admissible face states. It requires
# the Liu-Zhang limiter to be applied first so that cell averages and nodal values
# are admissible.
#
# Set `use_ratio_limiter = false` (e.g., via `trixi_include`) to see the run fail.

equations = CompressibleEulerEquations2D(1.4)

amplitude = 0.98
function initial_condition_density_wave_large(x, t, equations::CompressibleEulerEquations2D)
    RealT = eltype(x)
    v1 = convert(RealT, 0.1)
    v2 = convert(RealT, 0.2)
    rho = 1 + convert(RealT, amplitude) * sinpi(2 * (x[1] + x[2] - t * (v1 + v2)))
    p = 20
    return prim2cons(SVector(rho, v1, v2, p), equations)
end
initial_condition = initial_condition_density_wave_large

polydeg = 3
basis = GaussLegendreBasis(polydeg)
solver = DGSEM(basis, flux_lax_friedrichs)

coordinates_min = (-1.0, -1.0)
coordinates_max = (1.0, 1.0)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 5,
                periodicity = true)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_condition_periodic)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 2.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

stepsize_callback = StepsizeCallback(cfl = 0.5)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

local_limiter! = PositivityPreservingLimiterZhangShu(thresholds = (1.0e-8, 1.0e-8),
                                                     variables = (Trixi.density,
                                                                  pressure))
global_limiter! = PositivityPreservingLimiterLiuZhang(local_limiter!, semi)

use_ratio_limiter = true
if use_ratio_limiter
    limiter! = RatioLimiter(global_limiter!, semi; margin = 0.1)
else
    limiter! = global_limiter!
end

# apply the limiter once to the initial condition, since the face states of the
# interpolated initial data can already be inadmissible
limiter!(ode.u0, nothing, semi, first(tspan))

ode_solver = CarpenterKennedy2N54(; stage_limiter! = limiter!, step_limiter! = limiter!,
                                  williamson_condition = false)

sol = solve(ode, ode_solver;
            dt = 1.0, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
