# HOW5 case CL1 (Persson & Fidkowski): heaving and pitching NACA 0012 at M = 0.2, Re = 1000, Pr = 0.72,
# compressible Navier-Stokes with ECAV + LLF + LGL DGSEM (N = 3) in ALE form on a deforming O-grid.
#
# Motion on t ∈ [0, 2] (θ nose up, pivot at x = 1/3):
#   b1 = t²(t² - 4t + 4),  b2 = t²(3 - t)/4,  b3 = t³(-8t³ + 51t² - 111t + 84)/16
#   case 1: h = b2, θ = 0;  case 2: h = b2, θ = 60° b1;  case 3: h = b3, θ = 80° b1
#   case 0: pure periodic pitching θ = A0 sin(2πt/Tp), ramped in over the first period, no heave.
# The run starts with a precursor at rest on t ∈ [-T0, 0] (free stream → steady flow), then the motion.
# Outputs: W = ∫ (F_y ḣ + M θ̇) dt and I = ∫ F_y dt (M = moment about the pivot, nose up).
#
# Mesh: O-grid, ξ periodic around the airfoil (closed trailing edge), η from the wall to the far field at
# R = 100 chords. Nodes move as x = p + b(r0)(0, h) + Rot(-θ b(r0))(X - p), r0 = |X - p| in the reference mesh,
# b = 1 for r0 ≤ r1 and a quintic blend to 0 at r2: rigid near the airfoil, deforming in between, fixed far away.
# Port of `cl1_2d.py` (Python prototype).

using OrdinaryDiffEqLowStorageRK
using Trixi
using Printf

###############################################################################
# case parameters

case = 2                 # CL1 case (1, 2, 3) or 0 (pure periodic pitching)
T0 = 3.0                 # length of the precursor at rest
t_motion = 2.0           # CL1 motion ends at t = 2 (case 0: end of the run)
A0 = 30.0                # case 0: amplitude (deg)
Tp = 2.0                 # case 0: period
wall = true              # false: far field instead of the wall (free-stream preservation test)
save_dt = nothing        # e.g. 0.05: write HDF5 snapshots every save_dt (SaveSolutionCallbackALE)
output_directory = "out"
real_type = Float64      # e.g. Float32 (required on Apple GPUs)
storage_type = Array     # e.g. CuArray or MtlArray (GPU), see `SemidiscretizationALE`

gamma = 1.4
mach = 0.2
reynolds = 1000.0
prandtl = 0.72
p_inf = 1 / (gamma * mach^2)
mu = 1 / reynolds
pivot = SVector(1 / 3, 0.0)

equations = CompressibleEulerEquations2D(gamma)
# the free stream is also the far-field state, evaluated in the (GPU) kernels: capture `p_inf` as a
# constant of the real type (no double-precision values on Apple GPUs)
initial_condition_freestream = let p_inf = real_type(p_inf)
    function (x, t, equations)
        RealT = eltype(x)
        return prim2cons(SVector(one(RealT), one(RealT), zero(RealT), RealT(p_inf)),
                         equations)
    end
end

function cl1_motion(t)
    tt = clamp(t, 0.0, t_motion)
    on = 0.0 <= t <= t_motion
    if case == 0
        A, w = deg2rad(A0), 2 * pi / Tp
        z = min(tt / Tp, 1.0)
        r, dr = z^3 * (10 - 15 * z + 6 * z^2), 30 * z^2 * (1 - z)^2 / Tp
        return 0.0, 0.0, A * r * sin(w * tt), A * (dr * sin(w * tt) + r * w * cos(w * tt)) * on
    end
    b1, db1 = tt^2 * (tt^2 - 4 * tt + 4), 4 * tt^3 - 12 * tt^2 + 8 * tt
    b2, db2 = tt^2 * (3 - tt) / 4, (6 * tt - 3 * tt^2) / 4
    b3 = tt^3 * (-8 * tt^3 + 51 * tt^2 - 111 * tt + 84) / 16
    db3 = (-48 * tt^5 + 255 * tt^4 - 444 * tt^3 + 252 * tt^2) / 16
    h, hd = case == 3 ? (b3, db3) : (b2, db2)
    A = case == 1 ? 0.0 : (case == 2 ? deg2rad(60) : deg2rad(80))
    return h, hd * on, A * b1, A * db1 * on
end

###############################################################################
# mesh: O-grid around the NACA 0012 (closed trailing edge), far field at R = 100

cells_per_dimension = (40, 18)
polydeg = 3
R_far = 100.0            # far-field radius
beta = 7.6               # wall-normal stretching
kappa = -0.2             # trailing-edge clustering
r1 = 1.0                 # rigid for r0 <= r1
r2 = 5.0                 # fixed for r0 >= r2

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

# rigid heave and pitch for r0 ≤ r1, blended to a fixed mesh at r0 ≥ r2 (r0 = distance to the pivot)
motion = ALEBlendedRigidMotion(cl1_motion; pivot = pivot, r1 = r1, r2 = r2)

mesh = ALEMesh2D(reference_mapping_ogrid, cells_per_dimension, polydeg;
                 motion = motion, periodicity = (true, false),
                 wrap_seam = (true, false))

boundary_conditions = (y_neg = wall ? BoundaryConditionALENoSlipWall() :
                               BoundaryConditionALEFarField(initial_condition_freestream),
                       y_pos = BoundaryConditionALEFarField(initial_condition_freestream))

semi = SemidiscretizationALE(mesh, equations, initial_condition_freestream;
                             boundary_conditions, ecav = true, mu = mu, prandtl = prandtl,
                             real_type, storage_type)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (real_type(-T0), real_type(t_motion))
ode = semidiscretize(semi, tspan)

# loads, W and I (trapezoidal rule over the accepted steps with t ≥ 0)
mutable struct CL1Loads
    t::Float64
    integrand::NTuple{2, Float64}
    W::Float64
    I::Float64
    history::Vector{NTuple{5, Float64}}   # t, Fx, Fy, M (nose up), max eps
end
cl1_loads = CL1Loads(NaN, (0.0, 0.0), 0.0, 0.0, NTuple{5, Float64}[])
function (l::CL1Loads)(integrator)
    t = integrator.t
    h, hd, th, thd = cl1_motion(t)
    Fx, Fy, Mz = ale_wall_loads(semi, integrator.u, t; boundary = :y_neg,
                                pivot = SVector(pivot[1], pivot[2] + h),
                                evaluate = false)   # reuse the stepsize callback's evaluation
    M = -Mz
    f = (Fy * hd + M * thd, Fy)
    if t >= 0 && !isnan(l.t)
        dt = t - max(l.t, 0.0)
        l.W += 0.5 * dt * (f[1] + l.integrand[1])
        l.I += 0.5 * dt * (f[2] + l.integrand[2])
    end
    l.t, l.integrand = t, f
    push!(l.history, (t, Fx, Fy, M, maximum(semi.cache.eps)))
    Trixi.derivative_discontinuity!(integrator, false)
    return nothing
end
loads_callback = DiscreteCallback((u, t, integrator) -> true, cl1_loads;
                                  save_positions = (false, false),
                                  initialize = (cb, u, t, integrator) -> cb.affect!(integrator))

stepsize_callback = StepsizeCallbackALE(cfl = 0.8)
analysis_callback = AnalysisCallbackALE(interval = 2000)
callbacks = save_dt === nothing ?
            CallbackSet(stepsize_callback, analysis_callback, loads_callback) :
            CallbackSet(stepsize_callback, analysis_callback, loads_callback,
                        SaveSolutionCallbackALE(dt = save_dt; output_directory,
                                                prefix = "solution"))
save_times = save_dt === nothing ? Float64[] : collect(first(tspan):save_dt:last(tspan))

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = one(real_type), # needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks, adaptive = false,
            tstops = save_times)

@printf("CL1 case %d: W = %.6f, I = %.6f\n", case, cl1_loads.W, cl1_loads.I)
mkpath(output_directory)
open(joinpath(output_directory, "loads_history.txt"), "w") do io
    println(io, "# t Fx Fy M(nose up, about the pivot) max_eps")
    for h in cl1_loads.history
        @printf(io, "%.8f %+.8e %+.8e %+.8e %.4e\n", h...)
    end
end
