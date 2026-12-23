# Density wave on a deforming periodic mesh, compressible Euler, ECAV + LLF + LGL DGSEM in ALE form.
#
# Mesh: [-1, 1]^2 with K x K elements, x = X + A sin(πX) sin(πY) sin(2πt), y = Y + A sin(πX) sin(πY) sin(4πt).
# The interior of the mesh deforms, the boundary is fixed. J is advanced with the discrete GCL by the
# same Runge-Kutta method. Port of `ecav2d.py` / `conv2d.py` (Python prototypes).

using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization

equations = CompressibleEulerEquations2D(1.4)

function initial_condition_density_wave_ale(x, t, equations::CompressibleEulerEquations2D)
    v1, v2, p = 0.1, 0.2, 20.0
    rho = 1 + 0.1 * sinpi(2 * (x[1] + x[2] - t * (v1 + v2)))
    return prim2cons(SVector(rho, v1, v2, p), equations)
end

cells_per_dimension = (8, 8)
polydeg = 3
amplitude = 0.08          # 0 gives the static mesh
real_type = Float64       # e.g. Float32 (required on Apple GPUs)
storage_type = Array      # e.g. CuArray or MtlArray (GPU), see `SemidiscretizationALE`

reference_mapping(s, e) = SVector(-1 + 2 * s, -1 + 2 * e)
# captured as a local of the real type: keeps the node loop type-stable (and GPU compatible)
deforming_motion = let A = real_type(amplitude)
    function (X, t)
        bump = A * sinpi(X[1]) * sinpi(X[2])
        x = SVector(X[1] + bump * sinpi(2 * t), X[2] + bump * sinpi(4 * t))
        xdot = SVector(bump * 2 * pi * cospi(2 * t), bump * 4 * pi * cospi(4 * t))
        return x, xdot
    end
end

mesh = ALEMesh2D(reference_mapping, cells_per_dimension, polydeg;
                 motion = deforming_motion, periodicity = (true, true))

semi = SemidiscretizationALE(mesh, equations, initial_condition_density_wave_ale;
                             ecav = true, real_type, storage_type)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (real_type(0), real_type(0.4))
ode = semidiscretize(semi, tspan)

analysis_callback = AnalysisCallbackALE(interval = 100,
                                        exact_solution = initial_condition_density_wave_ale)
stepsize_callback = StepsizeCallbackALE(cfl = 0.2)
callbacks = CallbackSet(stepsize_callback, analysis_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = one(real_type), # needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks, adaptive = false)

l2_rho = ale_l2_error(semi, sol.u[end], sol.t[end], initial_condition_density_wave_ale)
println("L2 error of the density at t = ", sol.t[end], ": ", l2_rho)
