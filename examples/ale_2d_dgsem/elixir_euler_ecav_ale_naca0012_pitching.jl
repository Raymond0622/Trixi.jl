# Pitching NACA 0012, compressible Euler, M = 0.5, with ECAV + LLF + LGL DGSEM (N = 3) in ALE form.
# α(t) = α0 + A sin(ωt) about the quarter chord, A = 3°, reduced frequency k = ωc/(2U) = 0.2.
# O-grid (far field at R = 10); the airfoil and the elements with r0 ≤ r1 rotate rigidly, the mesh is
# blended to fixed at r0 = r2. Slip wall (state mirrored relative to the moving wall) and far field.
# Port of `airfoil2d.py` (Python prototype).

using OrdinaryDiffEqLowStorageRK
using Trixi
using Printf

###############################################################################
# semidiscretization

gamma = 1.4
mach = 0.5
alpha0 = 0.0             # mean angle of attack (deg)
amplitude = 3.0          # pitch amplitude (deg)
reduced_frequency = 0.2  # k = ωc/(2U)
omega = 2 * reduced_frequency * mach                       # ρ∞ = 1, p∞ = 1/γ, so c∞ = 1 and U = M
pivot = SVector(0.25, 0.0)
periods = 2.5

equations = CompressibleEulerEquations2D(gamma)
# also the far-field state, evaluated in the (GPU) kernels: capture the globals as constants
initial_condition_freestream = let mach = mach, gamma = gamma
    function (x, t, equations)
        RealT = eltype(x)
        return prim2cons(SVector(one(RealT), RealT(mach), zero(RealT), RealT(1 / gamma)),
                         equations)
    end
end

pitching_kinematics(t) = (0.0, 0.0, deg2rad(alpha0 + amplitude * sin(omega * t)),
                          deg2rad(amplitude) * omega * cos(omega * t))

cells_per_dimension = (40, 12)
polydeg = 3
R_far = 10.0             # far-field radius
beta = 4.5               # wall-normal stretching
kappa = -0.2             # trailing-edge clustering
r1 = 1.0                 # rigid for r0 <= r1
r2 = 4.0                 # fixed for r0 >= r2

naca0012(x) = 0.6 * (0.2969 * sqrt(max(x, 0.0)) - 0.1260 * x - 0.3516 * x^2 + 0.2843 * x^3 -
               0.1036 * x^4)
function reference_mapping_ogrid(s, e)
    th = 2 * pi * s                           # clockwise around the airfoil
    sig = th + kappa * sin(th)                # x = 1 - sin(σ/2): linear in σ at the trailing edge
    xs = 1 - sin(sig / 2)
    ys = -sign(sin(sig)) * naca0012(xs)
    xc, yc = 0.5 + R_far * cos(th), -R_far * sin(th)
    g = (exp(beta * e) - 1) / (exp(beta) - 1)
    return SVector(xs + g * (xc - xs), ys + g * (yc - ys))
end

motion = ALEBlendedRigidMotion(pitching_kinematics; pivot = pivot, r1 = r1, r2 = r2)
mesh = ALEMesh2D(reference_mapping_ogrid, cells_per_dimension, polydeg;
                 motion = motion, periodicity = (true, false), wrap_seam = (true, false))

boundary_conditions = (y_neg = BoundaryConditionALESlipWall(),
                       y_pos = BoundaryConditionALEFarField(initial_condition_freestream))

semi = SemidiscretizationALE(mesh, equations, initial_condition_freestream;
                             boundary_conditions, ecav = true)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, periods * 2 * pi / omega)
ode = semidiscretize(semi, tspan)

stepsize_callback = StepsizeCallbackALE(cfl = 0.8)
analysis_callback = AnalysisCallbackALE(interval = 1000)
callbacks = CallbackSet(stepsize_callback, analysis_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks, adaptive = false)

Fx, Fy, Mz = ale_wall_loads(semi, sol.u[end], sol.t[end]; boundary = :y_neg, pivot = pivot)
q_inf = 0.5 * mach^2
@printf("t = %.3f: Cl = %.5f, Cd = %.5f, Cm (nose up) = %.5f\n", sol.t[end],
        (Fy * cos(0) - Fx * sin(0)) / q_inf, Fx / q_inf, -Mz / q_inf)
