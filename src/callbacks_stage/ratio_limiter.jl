# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    RatioLimiter(pre_limiter!::PositivityPreservingLimiterLiuZhang, semi;
                 margin = 0.1, max_iterations = 20,
                 face_bounds = :none, bound_factor = 2, speed_factor = 1.5)

Limiter that keeps the face states of a Gauss-Legendre DGSEM admissible when the
face states are reconstructed from entropy variables, i.e., when the entropy
variables `v = cons2entropy(u)` are extrapolated from the Gauss volume nodes to the
element faces and the face state is `entropy2cons(v_face)`.

For the compressible Euler equations, `v_face` is admissible if and only if its last
component `v₅ = -ρ/p = -1/T` is negative. The Gauss-to-face extrapolation weights
`ℓⱼ(±1)` have alternating signs. With `P` the sum of the positive weights and `M` the
sum of the magnitudes of the negative weights (so `P - M = 1`), the extrapolated value
`q_face = Σⱼ ℓⱼ(±1) qⱼ` of positive data `qⱼ = ρⱼ/pⱼ` satisfies
`q_face ≥ P q_min - M q_max`. Hence the face state is admissible with margin,
`q_face ≥ margin * q_min`, whenever along every grid line of the element
```math
\\frac{T_\\max}{T_\\min} < r_\\delta = \\frac{P - \\delta}{M}, \\qquad \\delta = \\text{margin}.
```
For `margin = 0`, `r_0 = (Λ + 1)/(Λ - 1)` with the Lebesgue constant `Λ = P + M`
at the endpoint; e.g., `r_0 ≈ 2.078` for `polydeg = 3`. This bound is sharp.

Every call
1. applies the `pre_limiter!`. Its global step runs only if some cell average is not
   admissible and makes all cell averages admissible; its local Zhang-Shu step makes
   the nodal values admissible.
2. In each element, skips the element if the ratio test passes (this guarantees
   admissible face states).
3. Otherwise, blends `uⱼ ← ū + θ (uⱼ - ū)` (Zhang-Shu style, in conservative
   variables, with one `θ` for all variables) with the (now admissible) cell average
   `ū` and finds the largest `θ ∈ [0, 1]` by bisection such that the
   extrapolated entropy variables are admissible: all blended nodal states are
   admissible and `v₅,face ≤ margin * v₅(ū)` at all face points. `θ = 1` is tested
   first. The bisection keeps the invariant that the lower end passes (`θ = 0` always
   passes since all nodes and hence all face values then equal `ū`) and returns this
   lower end after `max_iterations` steps.

`face_bounds` adds conditions on the reconstructed face states
`u_face = entropy2cons(v_face)` to the bisection test of step 3. Admissible `v_face`
alone does not bound the face density, pressure, or velocity, which can exceed the
nodal values by orders of magnitude.
- `:none`: only `v₅,face ≤ margin * v₅(ū)` (and admissible blended nodes).
- `:factor`: additionally `ρ_min / κ ≤ ρ_face ≤ κ ρ_max` and
  `p_min / κ ≤ p_face ≤ κ p_max` with `κ = bound_factor` and the minima/maxima over
  the blended nodal values of the element, and `|v_face| + c_face ≤ s λ_max` with
  `s = speed_factor` and `λ_max` the largest blended nodal wave speed.
- `:nodal`: additionally `ρ_face`, `p_face`, and each velocity component of the face
  state lie within the range of the blended nodal values of the element.
For `face_bounds ≠ :none`, step 2 (skip by the ratio test) is not used, since the
ratio test does not bound the face states, and every element is tested with `θ = 1`
first. All bounds hold for `θ = 0` (up to round-off), since all face states are then
`ū`.

The ratio test of step 2 runs after the global Liu-Zhang step since that step
shifts the nodal values of all elements, including elements whose averages were
admissible (the conservation correction is distributed over all elements). An
element with an inadmissible average always fails the ratio test, since the ratio
test requires admissible nodal values.

Since the blend is linear in the conservative variables, it preserves the cell
average.

The limiting coefficient `θ` of the most recent call is stored for each element in the
field `limiting_coefficients` (`1` means no limiting).

Currently implemented for [`CompressibleEulerEquations1D`](@ref) and
[`CompressibleEulerEquations2D`](@ref) on a [`TreeMesh`](@ref) with a
[`GaussLegendreBasis`](@ref), which is the setting where the Gauss face states are
reconstructed from entropy variables.
"""
struct RatioLimiter{PreLimiter <: PositivityPreservingLimiterLiuZhang, RealT <: Real,
                    Reconstruction}
    pre_limiter!::PreLimiter
    margin::RealT
    ratio_threshold::RealT
    max_iterations::Int
    face_bounds::Symbol
    bound_factor::RealT
    speed_factor::RealT
    limiting_coefficients::Vector{RealT}
    # `nothing` for a Gauss basis (reconstructed states are the faces). For an LGL
    # basis with `VolumeIntegralWeakFormGauss(; entropy_projection = true)`, the
    # reconstructed states are the volume Gauss points `u(I v)`; the faces are LGL
    # nodes. Holds `I` (LGL → Gauss interpolation).
    reconstruction::Reconstruction
end

function RatioLimiter(pre_limiter!::PositivityPreservingLimiterLiuZhang,
                      semi::AbstractSemidiscretization;
                      margin = 0.1, max_iterations = 20,
                      face_bounds = :none, bound_factor = 2, speed_factor = 1.5)
    mesh, equations, dg, cache = mesh_equations_solver_cache(semi)
    check_ratio_limiter_setup(mesh, equations, dg)

    RealT = real(dg)
    margin = convert(RealT, margin)
    if !(0 <= margin < 1)
        throw(ArgumentError("`margin` must lie in [0, 1); got $margin."))
    end
    if max_iterations < 1
        throw(ArgumentError("`max_iterations` must be positive; got $max_iterations."))
    end
    if !(face_bounds in (:none, :factor, :nodal))
        throw(ArgumentError("`face_bounds` must be `:none`, `:factor`, or `:nodal`; got $face_bounds."))
    end
    bound_factor = convert(RealT, bound_factor)
    speed_factor = convert(RealT, speed_factor)
    if !(bound_factor >= 1 && speed_factor >= 1)
        throw(ArgumentError("`bound_factor` and `speed_factor` must be ≥ 1."))
    end

    ratio_threshold = calc_ratio_limiter_threshold(dg.basis, margin)
    limiting_coefficients = ones(RealT, nelements(dg, cache))
    reconstruction = ratio_limiter_reconstruction(dg, equations)

    return RatioLimiter(pre_limiter!, margin, ratio_threshold, Int(max_iterations),
                        Symbol(face_bounds), bound_factor, speed_factor,
                        limiting_coefficients, reconstruction)
end

function check_ratio_limiter_setup(mesh::TreeMesh{1},
                                   equations::CompressibleEulerEquations1D,
                                   dg::DGSEM{<:GaussLegendreBasis})
    return nothing
end

function check_ratio_limiter_setup(mesh::TreeMesh{2},
                                   equations::CompressibleEulerEquations2D,
                                   dg::DGSEM{<:GaussLegendreBasis})
    return nothing
end

# LGL storage, Gauss-quadrature weak form with entropy projection (1D)
function check_ratio_limiter_setup(mesh::TreeMesh{1},
                                   equations::CompressibleEulerEquations1D,
                                   dg::DGSEM{<:LobattoLegendreBasis, <:Any, <:Any,
                                             <:VolumeIntegralWeakFormGauss{true}})
    return nothing
end

# LGL storage, Gauss-quadrature weak form with entropy projection (2D, conforming
# `TreeMesh` or curved `P4estMesh`): the reconstructed states are the volume Gauss points
# `u((I ⊗ I) v)` and the Gauss face nodes `u(I v_face)`.
function check_ratio_limiter_setup(mesh::Union{TreeMesh{2}, P4estMesh{2}},
                                   equations::CompressibleEulerEquations2D,
                                   dg::DGSEM{<:LobattoLegendreBasis, <:Any, <:Any,
                                             <:VolumeIntegralWeakFormGauss{true}})
    return nothing
end

# LGL storage, Gauss-quadrature weak form with entropy projection (3D, conforming
# periodic `TreeMesh`): volume Gauss points `u((I ⊗ I ⊗ I) v)` and Gauss face nodes
# `u((I ⊗ I) v_face)`.
function check_ratio_limiter_setup(mesh::TreeMesh{3},
                                   equations::CompressibleEulerEquations3D,
                                   dg::DGSEM{<:LobattoLegendreBasis, <:Any, <:Any,
                                             <:VolumeIntegralWeakFormGauss{true}})
    return nothing
end

ratio_limiter_reconstruction(dg, equations) = nothing
function ratio_limiter_reconstruction(dg::DGSEM{<:LobattoLegendreBasis}, equations)
    I_lg, _, _ = gauss_volume_quadrature_operators(dg.basis)
    ndims(equations) == 1 && return (; I_lg)
    # per-thread buffers for v(u_L) and (I ⊗ ... ⊗ I) v(u_L)
    n = nnodes(dg)
    dims = ntuple(_ -> n, ndims(equations))
    buffer() = [Array{real(dg), ndims(equations) + 1}(undef, nvariables(equations),
                                                       dims...)
                for _ in 1:Threads.maxthreadid()]
    return (; I_lg, v_threaded = buffer(), v_gauss_threaded = buffer(),
            tmp_threaded = buffer(), tmp2_threaded = buffer())
end

# Not used for the LGL reconstruction (the Gauss-point states are checked directly).
calc_ratio_limiter_threshold(basis::LobattoLegendreBasis, margin) = floatmax(real(basis))

function check_ratio_limiter_setup(mesh, equations, dg)
    throw(ArgumentError("RatioLimiter is only implemented for CompressibleEulerEquations1D/2D " *
                        "on a TreeMesh with a GaussLegendreBasis, or with LGL storage and " *
                        "`VolumeIntegralWeakFormGauss(; entropy_projection = true)` " *
                        "(2D: TreeMesh or P4estMesh; 3D: TreeMesh); got mesh $(typeof(mesh)), " *
                        "equations $(typeof(equations)), and solver $(typeof(dg))."))
end

# Largest admissible per-line temperature ratio `(P - margin) / M` over both faces,
# where `P` (`M`) is the sum of the positive (magnitudes of the negative)
# extrapolation weights to the face.
function calc_ratio_limiter_threshold(basis::GaussLegendreBasis, margin)
    L = basis.boundary_interpolation
    RealT = real(basis)
    ratio_threshold = floatmax(RealT)
    for col in axes(L, 2)
        P = zero(RealT)
        M = zero(RealT)
        for i in axes(L, 1)
            P += max(L[i, col], 0)
            M -= min(L[i, col], 0)
        end
        if M > 0
            ratio_threshold = min(ratio_threshold, (P - margin) / M)
        end
    end
    return ratio_threshold
end

function Base.show(io::IO, limiter::RatioLimiter)
    @nospecialize limiter # reduce precompilation time
    print(io, "RatioLimiter(pre_limiter!=",
          Base.typename(typeof(limiter.pre_limiter!)).name)
    print(io, ", margin=", limiter.margin)
    print(io, ", ratio_threshold=", limiter.ratio_threshold)
    print(io, ", max_iterations=", limiter.max_iterations)
    print(io, ", face_bounds=", limiter.face_bounds)
    if limiter.face_bounds === :factor
        print(io, ", bound_factor=", limiter.bound_factor)
        print(io, ", speed_factor=", limiter.speed_factor)
    end
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", limiter::RatioLimiter)
    @nospecialize limiter # reduce precompilation time
    if get(io, :compact, false)
        show(io, limiter)
    else
        setup = Pair{String, Any}["pre_limiter!" => Base.typename(typeof(limiter.pre_limiter!)).name,
            "margin" => limiter.margin,
            "ratio threshold T_max/T_min" => limiter.ratio_threshold,
            "max_iterations" => limiter.max_iterations,
            "face_bounds" => limiter.face_bounds]
        if limiter.face_bounds === :factor
            push!(setup, "bound_factor" => limiter.bound_factor)
            push!(setup, "speed_factor" => limiter.speed_factor)
        end
        summary_box(io, "RatioLimiter", setup)
    end
end

function (limiter!::RatioLimiter)(u_ode, integrator, semi::AbstractSemidiscretization,
                                  t)
    # Admissible cell averages (global Liu-Zhang step, only active if some cell
    # average is inadmissible) and admissible nodal values (local Zhang-Shu step).
    limiter!.pre_limiter!(u_ode, integrator, semi, t)

    @trixi_timeit timer() "ratio limiter" begin
        mesh, equations, dg, cache = mesh_equations_solver_cache(semi)
        u = wrap_array(u_ode, semi)

        # resize if the number of elements has changed (e.g., due to AMR)
        n_elements = nelements(dg, cache)
        if length(limiter!.limiting_coefficients) != n_elements
            resize!(limiter!.limiting_coefficients, n_elements)
        end

        # 0: none, 1: factor, 2: nodal (an integer keeps the threaded loop type stable)
        mode = limiter!.face_bounds === :none ? 0 :
               (limiter!.face_bounds === :factor ? 1 : 2)
        face_check = (; mode, bound_factor = limiter!.bound_factor,
                      speed_factor = limiter!.speed_factor,
                      reconstruction = limiter!.reconstruction)
        limiter_ratio!(u, limiter!.limiting_coefficients, limiter!.margin,
                       limiter!.ratio_threshold, limiter!.max_iterations, face_check,
                       mesh, equations, dg, cache)
    end

    return nothing
end

function limiter_ratio!(u, limiting_coefficients, margin, ratio_threshold,
                        max_iterations, face_check, mesh, equations, dg::DGSEM, cache)
    @threaded for element in eachelement(dg, cache)
        u_mean = compute_u_mean(u, element, mesh, equations, dg, cache)
        theta = calc_ratio_limiter_theta(u, u_mean, element, margin, ratio_threshold,
                                         max_iterations, face_check, mesh, equations,
                                         dg)
        limiting_coefficients[element] = theta
        theta < 1 || continue

        ratio_limiter_blend!(u, u_mean, theta, element, mesh, equations, dg)
    end

    return nothing
end

@inline function calc_ratio_limiter_theta(u, u_mean, element, margin, ratio_threshold,
                                          max_iterations, face_check, mesh,
                                          equations, dg)
    theta_lo = zero(margin)
    theta_hi = one(margin)

    if face_check.reconstruction !== nothing
        # LGL storage: check the reconstructed Gauss-point states directly (all modes)
        ratio_limiter_gauss_states_pass(u, u_mean, theta_hi, margin, face_check,
                                        element, mesh, equations, dg) &&
            return theta_hi
        for _ in 1:max_iterations
            theta = 0.5f0 * (theta_lo + theta_hi)
            if ratio_limiter_gauss_states_pass(u, u_mean, theta, margin, face_check,
                                               element, mesh, equations, dg)
                theta_lo = theta
            else
                theta_hi = theta
            end
        end
        return theta_lo
    end

    if face_check.mode == 0
        # 1. skip: the ratio test guarantees admissible faces
        if ratio_limiter_lines_pass(u, u_mean, theta_hi, ratio_threshold, element,
                                    mesh, equations, dg)
            return theta_hi
        end

        # 2. the extrapolated entropy variables of the unlimited solution are admissible
        if ratio_limiter_faces_pass(u, u_mean, theta_hi, margin, element,
                                    mesh, equations, dg)
            return theta_hi
        end
    else
        # the face states of the unlimited solution satisfy the bounds
        if ratio_limiter_face_states_pass(u, u_mean, theta_hi, margin, face_check,
                                          element, mesh, equations, dg)
            return theta_hi
        end
    end

    # 3. bisection on the admissibility of the extrapolated entropy variables;
    #    `theta_lo` always passes, `theta_hi` fails
    for _ in 1:max_iterations
        theta = 0.5f0 * (theta_lo + theta_hi)
        passes = face_check.mode == 0 ?
                 ratio_limiter_faces_pass(u, u_mean, theta, margin, element,
                                          mesh, equations, dg) :
                 ratio_limiter_face_states_pass(u, u_mean, theta, margin, face_check,
                                                element, mesh, equations, dg)
        if passes
            theta_lo = theta
        else
            theta_hi = theta
        end
    end

    return theta_lo
end

# Blended state on the segment between the cell average and the nodal value.
# The same expression is used for testing and for updating the solution.
@inline ratio_limiter_blend(u_node, u_mean, theta) = u_mean + theta * (u_node - u_mean)

# Temperature `p/ρ` (gas constant 1), `NaN` for inadmissible states so that every
# comparison involving it fails.
@inline function ratio_limiter_temperature(u, equations)
    rho = density(u, equations)
    p = pressure(u, equations)
    return (rho > 0 && p > 0) ? p / rho : oftype(p, NaN)
end

# Inverse temperature `ρ/p = -v₅`, `NaN` for inadmissible states.
@inline function ratio_limiter_inverse_temperature(u, equations)
    rho = density(u, equations)
    p = pressure(u, equations)
    return (rho > 0 && p > 0) ? rho / p : oftype(p, NaN)
end

@inline function ratio_limiter_blended_temperature(u, u_mean, theta, equations, dg,
                                                   indices...)
    u_node = get_node_vars(u, equations, dg, indices...)
    return ratio_limiter_temperature(ratio_limiter_blend(u_node, u_mean, theta),
                                     equations)
end

# `T_min > 0` and `T_max < ratio_threshold * T_min` (both fail for `NaN`)
@inline function ratio_limiter_line_ratio_ok(T_min, T_max, ratio_threshold)
    return T_min > 0 && T_max < ratio_threshold * T_min
end

###############################################################################
# 1D

@inline function ratio_limiter_lines_pass(u, u_mean, theta, ratio_threshold, element,
                                          mesh::TreeMesh{1}, equations, dg)
    T_min = T_max = ratio_limiter_blended_temperature(u, u_mean, theta, equations, dg,
                                                      1, element)
    for i in 2:nnodes(dg)
        T = ratio_limiter_blended_temperature(u, u_mean, theta, equations, dg,
                                              i, element)
        T_min = min(T_min, T)
        T_max = max(T_max, T)
    end
    return ratio_limiter_line_ratio_ok(T_min, T_max, ratio_threshold)
end

# Face values of `q = ρ/p` of the blended solution, extrapolated with the same Gauss
# boundary interpolation that the solver applies to the entropy variables
# (`v₅ = -q`). Inadmissible blended nodal states give `NaN` and fail the test.
@inline function ratio_limiter_blended_inverse_temperature(u, u_mean, theta, equations,
                                                           dg, indices...)
    u_node = get_node_vars(u, equations, dg, indices...)
    return ratio_limiter_inverse_temperature(ratio_limiter_blend(u_node, u_mean, theta),
                                             equations)
end

@inline function ratio_limiter_faces_pass(u, u_mean, theta, margin, element,
                                          mesh::TreeMesh{1}, equations, dg)
    L = dg.basis.boundary_interpolation
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)
    for col in 1:2
        q_face = zero(q_target)
        for i in eachnode(dg)
            q_face += L[i, col] *
                      ratio_limiter_blended_inverse_temperature(u, u_mean, theta,
                                                                equations, dg,
                                                                i, element)
        end
        q_face > q_target || return false
    end
    return true
end

@inline function ratio_limiter_blend!(u, u_mean, theta, element, mesh::TreeMesh{1},
                                      equations, dg)
    for i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, element)
        set_node_vars!(u, ratio_limiter_blend(u_node, u_mean, theta),
                       equations, dg, i, element)
    end
    return nothing
end

###############################################################################
# 2D

# Ratio test along every x-line (fixed `j`) and every y-line (fixed `i`), since the
# Gauss face values at `ξ = ±1` (`η = ±1`) only depend on the nodes of one x-line
# (y-line).
@inline function ratio_limiter_lines_pass(u, u_mean, theta, ratio_threshold, element,
                                          mesh::TreeMesh{2}, equations, dg)
    for l in eachnode(dg)
        # x-line j = l
        T_min = T_max = ratio_limiter_blended_temperature(u, u_mean, theta, equations,
                                                          dg, 1, l, element)
        for i in 2:nnodes(dg)
            T = ratio_limiter_blended_temperature(u, u_mean, theta, equations, dg,
                                                  i, l, element)
            T_min = min(T_min, T)
            T_max = max(T_max, T)
        end
        ratio_limiter_line_ratio_ok(T_min, T_max, ratio_threshold) || return false

        # y-line i = l
        T_min = T_max = ratio_limiter_blended_temperature(u, u_mean, theta, equations,
                                                          dg, l, 1, element)
        for j in 2:nnodes(dg)
            T = ratio_limiter_blended_temperature(u, u_mean, theta, equations, dg,
                                                  l, j, element)
            T_min = min(T_min, T)
            T_max = max(T_max, T)
        end
        ratio_limiter_line_ratio_ok(T_min, T_max, ratio_threshold) || return false
    end
    return true
end

@inline function ratio_limiter_faces_pass(u, u_mean, theta, margin, element,
                                          mesh::TreeMesh{2}, equations, dg)
    L = dg.basis.boundary_interpolation
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)
    for l in eachnode(dg), col in 1:2
        # faces ξ = ∓1 at η = η_l
        q_face = zero(q_target)
        for i in eachnode(dg)
            q_face += L[i, col] *
                      ratio_limiter_blended_inverse_temperature(u, u_mean, theta,
                                                                equations, dg,
                                                                i, l, element)
        end
        q_face > q_target || return false

        # faces η = ∓1 at ξ = ξ_l
        q_face = zero(q_target)
        for j in eachnode(dg)
            q_face += L[j, col] *
                      ratio_limiter_blended_inverse_temperature(u, u_mean, theta,
                                                                equations, dg,
                                                                l, j, element)
        end
        q_face > q_target || return false
    end
    return true
end

@inline function ratio_limiter_blend!(u, u_mean, theta, element, mesh::TreeMesh{2},
                                      equations, dg)
    for j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, element)
        set_node_vars!(u, ratio_limiter_blend(u_node, u_mean, theta),
                       equations, dg, i, j, element)
    end
    return nothing
end
###############################################################################
# Bounds on the reconstructed face states `u_face = entropy2cons(v_face)`

# relative slack so that `θ = 0` (all face states equal `ū` up to round-off) passes
@inline ratio_limiter_slack(::Type{RealT}) where {RealT} = 1000 * eps(RealT)

# Running nodal bounds: (rho_min, rho_max, p_min, p_max, speed_max, vel_min, vel_max),
# where `vel_min`/`vel_max` are `SVector`s of the velocity components.
@inline function ratio_limiter_init_bounds(u_node, equations)
    prim = cons2prim(u_node, equations)
    rho = first(prim)
    p = last(prim)
    vel = ratio_limiter_velocity(prim)
    speed = sqrt(sum(abs2, vel)) + sqrt(equations.gamma * p / rho)
    return (rho, rho, p, p, speed, vel, vel)
end

@inline function ratio_limiter_update_bounds(bounds, u_node, equations)
    b = ratio_limiter_init_bounds(u_node, equations)
    return (min(bounds[1], b[1]), max(bounds[2], b[2]), min(bounds[3], b[3]),
            max(bounds[4], b[4]), max(bounds[5], b[5]), min.(bounds[6], b[6]),
            max.(bounds[7], b[7]))
end

@inline ratio_limiter_velocity(prim::SVector{3}) = SVector(prim[2])
@inline ratio_limiter_velocity(prim::SVector{4}) = SVector(prim[2], prim[3])
@inline ratio_limiter_velocity(prim::SVector{5}) = SVector(prim[2], prim[3], prim[4])

# Check one reconstructed face state against the nodal bounds.
@inline function ratio_limiter_face_state_ok(v_face, q_target, bounds, face_check,
                                             equations)
    # admissible entropy variables (with margin)
    -last(v_face) > q_target || return false
    u_face = entropy2cons(v_face, equations)
    prim = cons2prim(u_face, equations)
    rho = first(prim)
    p = last(prim)
    (isfinite(rho) && isfinite(p) && rho > 0 && p > 0) || return false
    # `face_bounds = :none`: admissibility with margin only
    face_check.mode == 0 && return true

    rho_min, rho_max, p_min, p_max, speed_max, vel_min, vel_max = bounds
    slack = ratio_limiter_slack(typeof(rho))
    if face_check.mode == 1
        kappa = face_check.bound_factor
        rho_min = rho_min / kappa
        rho_max = rho_max * kappa
        p_min = p_min / kappa
        p_max = p_max * kappa
    end
    (rho >= rho_min * (1 - slack) && rho <= rho_max * (1 + slack)) || return false
    (p >= p_min * (1 - slack) && p <= p_max * (1 + slack)) || return false

    vel = ratio_limiter_velocity(prim)
    if face_check.mode == 1
        speed = sqrt(sum(abs2, vel)) + sqrt(equations.gamma * p / rho)
        speed <= face_check.speed_factor * speed_max * (1 + slack) || return false
    else
        # velocity components within the nodal range; round-off slack relative to
        # the largest nodal wave speed
        vel_slack = slack * speed_max
        all(vel .>= vel_min .- vel_slack) || return false
        all(vel .<= vel_max .+ vel_slack) || return false
    end
    return true
end

@inline function ratio_limiter_blended_node(u, u_mean, theta, equations, dg,
                                            indices...)
    u_node = get_node_vars(u, equations, dg, indices...)
    return ratio_limiter_blend(u_node, u_mean, theta)
end

@inline function ratio_limiter_admissible(u_node, equations)
    rho = density(u_node, equations)
    p = pressure(u_node, equations)
    return isfinite(rho) && isfinite(p) && rho > 0 && p > 0
end

@inline function ratio_limiter_face_states_pass(u, u_mean, theta, margin, face_check,
                                                element, mesh::TreeMesh{1},
                                                equations, dg)
    L = dg.basis.boundary_interpolation
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)

    # nodal bounds of the blended solution (all blended nodes must be admissible)
    u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, 1, element)
    ratio_limiter_admissible(u_node, equations) || return false
    bounds = ratio_limiter_init_bounds(u_node, equations)
    for i in 2:nnodes(dg)
        u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, i, element)
        ratio_limiter_admissible(u_node, equations) || return false
        bounds = ratio_limiter_update_bounds(bounds, u_node, equations)
    end

    for col in 1:2
        v_face = L[1, col] *
                 cons2entropy(ratio_limiter_blended_node(u, u_mean, theta, equations,
                                                         dg, 1, element), equations)
        for i in 2:nnodes(dg)
            v_face = v_face +
                     L[i, col] *
                     cons2entropy(ratio_limiter_blended_node(u, u_mean, theta,
                                                             equations, dg, i,
                                                             element), equations)
        end
        ratio_limiter_face_state_ok(v_face, q_target, bounds, face_check, equations) ||
            return false
    end
    return true
end

@inline function ratio_limiter_face_states_pass(u, u_mean, theta, margin, face_check,
                                                element, mesh::TreeMesh{2},
                                                equations, dg)
    L = dg.basis.boundary_interpolation
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)

    # element-wide nodal bounds of the blended solution
    u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, 1, 1, element)
    ratio_limiter_admissible(u_node, equations) || return false
    bounds = ratio_limiter_init_bounds(u_node, equations)
    for j in eachnode(dg), i in eachnode(dg)
        u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, i, j,
                                            element)
        ratio_limiter_admissible(u_node, equations) || return false
        bounds = ratio_limiter_update_bounds(bounds, u_node, equations)
    end

    for l in eachnode(dg), col in 1:2
        # faces ξ = ∓1 at η = η_l
        v_face = L[1, col] *
                 cons2entropy(ratio_limiter_blended_node(u, u_mean, theta, equations,
                                                         dg, 1, l, element), equations)
        for i in 2:nnodes(dg)
            v_face = v_face +
                     L[i, col] *
                     cons2entropy(ratio_limiter_blended_node(u, u_mean, theta,
                                                             equations, dg, i, l,
                                                             element), equations)
        end
        ratio_limiter_face_state_ok(v_face, q_target, bounds, face_check, equations) ||
            return false

        # faces η = ∓1 at ξ = ξ_l
        v_face = L[1, col] *
                 cons2entropy(ratio_limiter_blended_node(u, u_mean, theta, equations,
                                                         dg, l, 1, element), equations)
        for j in 2:nnodes(dg)
            v_face = v_face +
                     L[j, col] *
                     cons2entropy(ratio_limiter_blended_node(u, u_mean, theta,
                                                             equations, dg, l, j,
                                                             element), equations)
        end
        ratio_limiter_face_state_ok(v_face, q_target, bounds, face_check, equations) ||
            return false
    end
    return true
end

# LGL storage with `VolumeIntegralWeakFormGauss(; entropy_projection = true)`:
# blended nodes admissible, and every reconstructed Gauss-point state
# `u(Σ_j I[q, j] v(u_j(θ)))` passes the margin (and bounds) test of a face state.
@inline function ratio_limiter_gauss_states_pass(u, u_mean, theta, margin, face_check,
                                                 element, mesh::TreeMesh{1},
                                                 equations, dg)
    I_lg = face_check.reconstruction.I_lg
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)

    u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, 1, element)
    ratio_limiter_admissible(u_node, equations) || return false
    bounds = ratio_limiter_init_bounds(u_node, equations)
    for i in 2:nnodes(dg)
        u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, i, element)
        ratio_limiter_admissible(u_node, equations) || return false
        bounds = ratio_limiter_update_bounds(bounds, u_node, equations)
    end

    for q in axes(I_lg, 1)
        v_q = I_lg[q, 1] *
              cons2entropy(ratio_limiter_blended_node(u, u_mean, theta, equations, dg,
                                                      1, element), equations)
        for i in 2:nnodes(dg)
            v_q = v_q +
                  I_lg[q, i] *
                  cons2entropy(ratio_limiter_blended_node(u, u_mean, theta, equations,
                                                          dg, i, element), equations)
        end
        ratio_limiter_face_state_ok(v_q, q_target, bounds, face_check, equations) ||
            return false
    end
    return true
end

# LGL storage with `VolumeIntegralWeakFormGauss(; entropy_projection = true)` (2D):
# blended nodes admissible, and every reconstructed state passes the margin (and
# bounds) test of a face state: the volume Gauss points `u((I ⊗ I) v(u(θ)))` used by the
# volume integral and the Gauss face nodes `u(I v(u_face(θ)))` used by the Riemann
# fluxes and the ECAV residual.
@inline function ratio_limiter_gauss_states_pass(u, u_mean, theta, margin, face_check,
                                                 element,
                                                 mesh::Union{TreeMesh{2},
                                                             P4estMesh{2}},
                                                 equations, dg)
    (; I_lg) = face_check.reconstruction
    tid = Threads.threadid()
    v_nodes = face_check.reconstruction.v_threaded[tid]
    v_gauss = face_check.reconstruction.v_gauss_threaded[tid]
    tmp = face_check.reconstruction.tmp_threaded[tid]
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)
    n = nnodes(dg)

    u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, 1, 1, element)
    ratio_limiter_admissible(u_node, equations) || return false
    bounds = ratio_limiter_init_bounds(u_node, equations)
    for j in eachnode(dg), i in eachnode(dg)
        u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, i, j,
                                            element)
        ratio_limiter_admissible(u_node, equations) || return false
        bounds = ratio_limiter_update_bounds(bounds, u_node, equations)
        set_node_vars!(v_nodes, cons2entropy(u_node, equations), equations, dg, i, j)
    end

    # volume Gauss points
    multiply_dimensionwise!(v_gauss, I_lg, v_nodes, tmp)
    for j in eachnode(dg), i in eachnode(dg)
        ratio_limiter_face_state_ok(get_node_vars(v_gauss, equations, dg, i, j),
                                    q_target, bounds, face_check, equations) ||
            return false
    end

    # Gauss face nodes: ξ = -1, +1 (along η) and η = -1, +1 (along ξ)
    for k in eachnode(dg)
        v_xm = v_xp = v_ym = v_yp = zero(get_node_vars(v_nodes, equations, dg, 1, 1))
        for l in eachnode(dg)
            v_xm = v_xm + I_lg[k, l] * get_node_vars(v_nodes, equations, dg, 1, l)
            v_xp = v_xp + I_lg[k, l] * get_node_vars(v_nodes, equations, dg, n, l)
            v_ym = v_ym + I_lg[k, l] * get_node_vars(v_nodes, equations, dg, l, 1)
            v_yp = v_yp + I_lg[k, l] * get_node_vars(v_nodes, equations, dg, l, n)
        end
        for v_face in (v_xm, v_xp, v_ym, v_yp)
            ratio_limiter_face_state_ok(v_face, q_target, bounds, face_check,
                                        equations) || return false
        end
    end
    return true
end

# `ratio_limiter_blend!` for a curved `P4estMesh{2}` (the blend is nodal, so it is
# the same as on a `TreeMesh{2}`; the cell average `ū` is J-weighted)
@inline function ratio_limiter_blend!(u, u_mean, theta, element, mesh::P4estMesh{2},
                                      equations, dg)
    for j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, element)
        set_node_vars!(u, ratio_limiter_blend(u_node, u_mean, theta),
                       equations, dg, i, j, element)
    end
    return nothing
end

# LGL storage with `VolumeIntegralWeakFormGauss(; entropy_projection = true)` (3D):
# blended nodes admissible, and the volume Gauss points `u((I ⊗ I ⊗ I) v(u(θ)))` and the
# Gauss face nodes `u((I ⊗ I) v(u_face(θ)))` pass the margin (and bounds) test.
@inline function ratio_limiter_gauss_states_pass(u, u_mean, theta, margin, face_check,
                                                 element, mesh::TreeMesh{3},
                                                 equations, dg)
    (; I_lg) = face_check.reconstruction
    tid = Threads.threadid()
    v_nodes = face_check.reconstruction.v_threaded[tid]
    v_gauss = face_check.reconstruction.v_gauss_threaded[tid]
    tmp = face_check.reconstruction.tmp_threaded[tid]
    tmp2 = face_check.reconstruction.tmp2_threaded[tid]
    q_target = margin * ratio_limiter_inverse_temperature(u_mean, equations)
    n = nnodes(dg)

    u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, 1, 1, 1,
                                        element)
    ratio_limiter_admissible(u_node, equations) || return false
    bounds = ratio_limiter_init_bounds(u_node, equations)
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        u_node = ratio_limiter_blended_node(u, u_mean, theta, equations, dg, i, j, k,
                                            element)
        ratio_limiter_admissible(u_node, equations) || return false
        bounds = ratio_limiter_update_bounds(bounds, u_node, equations)
        set_node_vars!(v_nodes, cons2entropy(u_node, equations), equations, dg,
                       i, j, k)
    end

    # volume Gauss points
    multiply_dimensionwise!(v_gauss, I_lg, v_nodes, tmp, tmp2)
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        ratio_limiter_face_state_ok(get_node_vars(v_gauss, equations, dg, i, j, k),
                                    q_target, bounds, face_check, equations) ||
            return false
    end

    # Gauss face nodes of the six faces
    for direction in 1:6, b in eachnode(dg), a in eachnode(dg)
        v_face = zero(get_node_vars(v_nodes, equations, dg, 1, 1, 1))
        for m in eachnode(dg), l in eachnode(dg)
            i, j, k = lgl_face_node_indices_3d(direction, l, m, n)
            v_face = v_face +
                     I_lg[a, l] * I_lg[b, m] *
                     get_node_vars(v_nodes, equations, dg, i, j, k)
        end
        ratio_limiter_face_state_ok(v_face, q_target, bounds, face_check,
                                    equations) || return false
    end
    return true
end

@inline function ratio_limiter_blend!(u, u_mean, theta, element, mesh::TreeMesh{3},
                                      equations, dg)
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, k, element)
        set_node_vars!(u, ratio_limiter_blend(u_node, u_mean, theta),
                       equations, dg, i, j, k, element)
    end
    return nothing
end
end # @muladd
