using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# Leblanc shock tube on Gauss-Legendre nodes with face-state limiters.
#
# Same initial condition and parameters as `elixir_euler_leblanc_limiter_liu_zhang.jl`,
# except:
# - `basis = GaussLegendreBasis(7)` (Gauss face states are reconstructed from entropy
#   variables extrapolated to the faces),
# - `VolumeIntegralWeakForm()`, since flux differencing is not available for
#   `GaussLegendreBasis`,
# - `limiter_variant` selects the stage/step limiter (a string so that `trixi_include`
#   can override it):
#     "none"      -> no limiting
#     "liu_zhang" -> `PositivityPreservingLimiterLiuZhang` only
#     "ratio"     -> `RatioLimiter` (Liu-Zhang first, then temperature-ratio bisection)
#     "face"      -> `FacePositivityLimiter` (Liu-Zhang first, then cell average if a
#                    face value of v₅ = -ρ/p fails the margin)

equations = CompressibleEulerEquations1D(5 / 3)

"""
    initial_condition_leblanc_shock_tube(x, t, equations::CompressibleEulerEquations1D)

Leblanc shock tube test case from Section 8.1.1 of
- Lin, Chan, Tomas (2023)
  A positivity preserving strategy for entropy stable discontinuous Galerkin
  discretizations of the compressible Euler and Navier-Stokes equations
  [DOI: 10.1016/j.jcp.2022.111850](https://doi.org/10.1016/j.jcp.2022.111850)
"""
function initial_condition_leblanc_shock_tube(x, t,
                                              equations::CompressibleEulerEquations1D)
    RealT = eltype(x)
    gamma = equations.gamma
    x_interface = RealT(0.33)

    rho_ll = one(RealT)
    v1_ll = zero(RealT)
    p_ll = (gamma - 1) * RealT(1.0e-1)

    rho_rr = RealT(1.0e-3)
    v1_rr = zero(RealT)
    p_rr = (gamma - 1) * RealT(1.0e-10)

    if x[1] < x_interface
        rho = rho_ll
        v1 = v1_ll
        p = p_ll
    elseif x[1] ≈ x_interface
        rho = (rho_ll + rho_rr) / 2
        v1 = (v1_ll + v1_rr) / 2
        p = (p_ll + p_rr) / 2
    else
        rho = rho_rr
        v1 = v1_rr
        p = p_rr
    end

    return prim2cons(SVector(rho, v1, p), equations)
end

initial_condition = initial_condition_leblanc_shock_tube
coordinates_min, coordinates_max = 0.0, 1.0
tspan = (0.0, 2 / 3)

surface_flux = flux_lax_friedrichs
basis = GaussLegendreBasis(7)
volume_integral = VolumeIntegralWeakForm()

solver = DGSEM(basis, surface_flux, volume_integral)

mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 9,
                periodicity = false)

boundary_conditions = (; x_neg = BoundaryConditionDirichlet(initial_condition),
                       x_pos = boundary_condition_do_nothing)

# "ecav" -> entropy-correction artificial viscosity (combined hyperbolic + viscous RHS,
#           physical viscosity mu = 0), "none" -> hyperbolic only
shock_capturing = "none"
if shock_capturing == "ecav"
    equations_parabolic = CompressibleNavierStokesDiffusion1D(equations; mu = 0.0,
                                                              Prandtl = 0.72,
                                                              gradient_variables = GradientVariablesEntropy())
    boundary_conditions_parabolic = (; x_neg = boundary_condition_do_nothing,
                                     x_pos = boundary_condition_do_nothing)
    semi = SemidiscretizationArtificialViscosity(mesh, (equations, equations_parabolic),
                                                 initial_condition, solver;
                                                 ecav_choice = :ecav,
                                                 combine_rhs = Trixi.True(),
                                                 solver_parabolic = Trixi.ParabolicFormulationBassiRebay1(),
                                                 boundary_conditions = (boundary_conditions,
                                                                        boundary_conditions_parabolic))
else
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                        boundary_conditions)
end

###############################################################################
# ODE solvers, callbacks etc.

ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_callback = AnalysisCallback(semi, interval = 5000)
alive_callback = AliveCallback(analysis_interval = 1000)
stepsize_callback = StepsizeCallback(cfl = 0.7)

thresholds = (1.0e-12, 1.0e-12)
variables = (Trixi.density, energy_internal)
local_limiter! = PositivityPreservingLimiterZhangShu(; thresholds, variables)
global_limiter! = PositivityPreservingLimiterLiuZhang(local_limiter!, semi;
                                                      record_davis_yin_iterations = true)

limiter_variant = "face"
limiter_margin = 0.1
# bounds on the reconstructed face states for "ratio": :none, :factor, or :nodal
face_bounds = :none
bound_factor = 2.0
speed_factor = 1.5
if limiter_variant == "none"
    limiter! = (u_ode, integrator, semi, t) -> nothing
elseif limiter_variant == "liu_zhang"
    limiter! = global_limiter!
elseif limiter_variant == "ratio"
    limiter! = RatioLimiter(global_limiter!, semi; margin = limiter_margin,
                            face_bounds, bound_factor, speed_factor)
elseif limiter_variant == "face"
    limiter! = FacePositivityLimiter(global_limiter!, semi; margin = limiter_margin)
else
    error("unknown limiter_variant = $limiter_variant")
end

# the face states of the interpolated initial data can already be inadmissible
limiter!(ode.u0, nothing, semi, first(tspan))

###############################################################################
# run the simulation

callbacks = CallbackSet(summary_callback, alive_callback, analysis_callback,
                        stepsize_callback)

sol = solve(ode,
            RDPK3SpFSAL35(; stage_limiter! = limiter!,
                          step_limiter! = limiter!, thread = Trixi.Threaded());
            adaptive = false, dt = 1, # overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
