# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

###############################################################################
# Entropy-correction artificial viscosity (ECAV) on moving (ALE) curvilinear meshes
#
# Collocated LGL DGSEM, weak form, on a logically rectangular Kx x Ky mesh of curved
# quadrilaterals x(ξ, η, t) that moves with a prescribed velocity ẋ. The unknowns are
# (Ju, J); J is advanced with the discrete geometric conservation law (GCL) by the same
# Runge-Kutta method:
#
#   d(Ju)/dt + ∂_ξ ĝ¹ + ∂_η ĝ² = ECAV (+ Navier-Stokes),   ĝⁱ = Jaⁱ ⋅ (F(u) - u ẋᵀ)
#   dJ/dt    = ∂_ξ (Ja¹ ⋅ ẋ) + ∂_η (Ja² ⋅ ẋ)                                   (GCL)
#
# Ja¹ = (y_η, -x_η), Ja² = (-y_ξ, x_ξ) come from differentiating the interpolated node
# coordinates at the current time, so the discrete metric identities hold to round-off.
#
# Cell entropy residual (φ = v⋅u - U = ρ, ψ = v⋅F - F_U = ρ𝐯, ν = n⋅ẋ, n = scaled normal):
#
#   δ_k = -Σ_nodes w (v⋅R - φ dJ/dt) - Σ_faces of k, outward Σ_face nodes w (v⋅g* - ψ⋅n + ν φ)
#
# ECAV: ε_k = max(0, -δ_k) / Σ_nodes w J θ⋅Kθ, θ = BR1 gradient of v, K = ∂u/∂v. The viscous
# term ∇⋅(ε_k K ∇v) carries no mesh-velocity term; at domain boundaries v* = v and the
# ECAV flux is zero. With ẋ = 0 everything reduces to the static ECAV of Chan (2025).
#
# Optional compressible Navier-Stokes terms (BR1 on the entropy-variable gradient, adiabatic
# no-slip moving walls) follow the same discretization; their dissipation is not credited
# when computing ε_k.
#
# Parallelization: every loop of the right-hand side is written as a function of a single
# element `(a, b)` (`ale_element!`), a single face node `(l, f, o)` (`ale_face_node!`) or a
# single boundary node `(l, o)` (`ale_boundary_node!`). On CPUs (`Array` storage) these are
# run with `Threads.@threads`; for other storage types (GPU arrays) or when a
# KernelAbstractions.jl backend is passed explicitly, the same functions are run by
# KernelAbstractions.jl kernels. Every element node is written by exactly one face node per
# direction, so no atomics are needed. Diagnostics, errors, wall loads and output are
# evaluated on the CPU (from host copies of the device arrays).
#
# This is a port of the Python prototypes `ecav2d.py` / `cl1_2d.py`; see
# `examples/ale_2d_dgsem/` for the test cases.
###############################################################################

"""
    ALEMesh2D(reference_mapping, cells_per_dimension, polydeg;
              motion = ALEStaticMotion(), periodicity = (true, true),
              wrap_seam = (false, false))

Logically rectangular mesh of `cells_per_dimension = (Kx, Ky)` curved quadrilaterals for the
moving-mesh (ALE) ECAV solver [`SemidiscretizationALE`](@ref).

- `reference_mapping(s, e)` maps logical coordinates `(s, e) ∈ [0, 1]^2` to the reference
  (time-independent) physical position `X::SVector{2}`.
- `motion(X, t)` returns `(x, ẋ)`, the position and velocity at time `t` of the point whose
  reference position is `X`. For GPU runs, `motion` is evaluated on the device and must use the
  real type of the semidiscretization (e.g. `Float32` constants on Apple GPUs).

Logical coordinates of shared face nodes are computed so that both copies are bit-identical,
which keeps the interface metrics single-valued. Set `wrap_seam[d] = true` for a periodic
direction `d` in which `reference_mapping` is itself periodic (e.g. the angle of an O-grid): the
last node row then uses logical coordinate 0 instead of 1, so the two copies of the seam nodes
are bit-identical as well. Leave it `false` for translation-periodic domains.
"""
struct ALEMesh2D{RefMap, Motion}
    reference_mapping::RefMap
    motion::Motion
    cells_per_dimension::NTuple{2, Int}
    periodicity::NTuple{2, Bool}
    wrap_seam::NTuple{2, Bool}
    polydeg::Int
end

function ALEMesh2D(reference_mapping, cells_per_dimension, polydeg;
                   motion = ALEStaticMotion(), periodicity = (true, true),
                   wrap_seam = (false, false))
    for d in 1:2
        if wrap_seam[d] && !periodicity[d]
            throw(ArgumentError("wrap_seam[$d] requires periodicity[$d]"))
        end
    end
    return ALEMesh2D(reference_mapping, motion, Tuple(cells_per_dimension),
                     Tuple(periodicity), Tuple(wrap_seam), polydeg)
end

"""
    ALEStaticMotion()

Mesh motion `x = X`, `ẋ = 0` (static mesh).
"""
struct ALEStaticMotion end
@inline (::ALEStaticMotion)(X, t) = (X, zero(X))

"""
    ALEBlendedRigidMotion(kinematics; pivot, r1, r2)

Rigid heave and pitch near a body, blended to a fixed far field (as used for pitching and heaving
airfoils): the node with reference position `X` moves to

    x = p + b(r0) (0, h) + Rot(-θ b(r0)) (X - p),   r0 = |X - p|,

with `b = 1` for `r0 ≤ r1`, a quintic blend to `0` at `r2`, and `b = 0` beyond. `kinematics(t)`
returns `(h, ḣ, θ, θ̇)` (θ positive nose up, in radians). It is evaluated once per right-hand-side
evaluation on the CPU, so it may use non-constant global parameters without slowing down the node
loops (and it never runs on a GPU).
"""
struct ALEBlendedRigidMotion{Kinematics, RealT <: Real}
    kinematics::Kinematics
    pivot::SVector{2, RealT}
    r1::RealT
    r2::RealT
end
function ALEBlendedRigidMotion(kinematics; pivot, r1, r2)
    return ALEBlendedRigidMotion(kinematics, SVector{2, Float64}(pivot[1], pivot[2]),
                                 Float64(r1), Float64(r2))
end

# Motions are evaluated in two steps: `ale_motion_parameters(motion, t)` once per evaluation
# (default: just `t`), then `ale_motion_node(motion, X, params)` at every node (default:
# `motion(X, t)`). Plain functions `motion(X, t)` work; they should only use constants or
# captured local variables to stay type-stable (and to be usable in GPU kernels).
@inline ale_motion_parameters(motion, t) = t
@inline ale_motion_node(motion, X, t) = motion(X, t)

function ale_motion_parameters(motion::ALEBlendedRigidMotion{<:Any, RealT},
                               t) where {RealT}
    h, hd, th, thd = motion.kinematics(t)
    return (RealT(h), RealT(hd), RealT(th), RealT(thd))
end

@inline function ale_motion_node(motion::ALEBlendedRigidMotion, X, params)
    h, hd, th, thd = params
    (; pivot, r1, r2) = motion
    RealT = typeof(r1)
    z = clamp((hypot(X[1] - pivot[1], X[2] - pivot[2]) - r1) / (r2 - r1),
              zero(RealT), one(RealT))
    bl = 1 - z^3 * (10 - 15 * z + 6 * z^2)
    a = -th * bl
    c, s = cos(a), sin(a)
    dx, dy = X[1] - pivot[1], X[2] - pivot[2]
    x = SVector(pivot[1] + c * dx - s * dy, pivot[2] + bl * h + s * dx + c * dy)
    om = -thd * bl
    yc = pivot[2] + bl * h                    # rotation centre of the node's ring
    xdot = SVector(-om * (x[2] - yc), om * (x[1] - pivot[1]) + bl * hd)
    return x, xdot
end

# convert the parameters of a motion to the real type of the semidiscretization
ale_convert_motion(motion, RealT) = motion
function ale_convert_motion(motion::ALEBlendedRigidMotion, RealT)
    return ALEBlendedRigidMotion(motion.kinematics, SVector{2, RealT}(motion.pivot),
                                 RealT(motion.r1), RealT(motion.r2))
end
# the part of a motion needed at the nodes (passed to the kernels; drops the kinematics,
# which are evaluated on the CPU)
ale_kernel_motion(motion) = motion
function ale_kernel_motion(motion::ALEBlendedRigidMotion)
    return ALEBlendedRigidMotion(nothing, motion.pivot, motion.r1, motion.r2)
end

function Base.show(io::IO, mesh::ALEMesh2D)
    print(io, "ALEMesh2D{", mesh.cells_per_dimension[1], "×", mesh.cells_per_dimension[2],
          ", polydeg = ", mesh.polydeg, ", periodicity = ", mesh.periodicity, "}")
end

# Boundary conditions ---------------------------------------------------------------------

"""
    BoundaryConditionALEFarField(state)

Far-field boundary for [`SemidiscretizationALE`](@ref): Lax-Friedrichs flux with the external
state `state(x, t, equations)` (conservative variables). Viscous terms: Navier-Stokes flux from
the interior, no ECAV flux.
"""
struct BoundaryConditionALEFarField{S}
    state::S
end

"""
    BoundaryConditionALESlipWall()

Moving slip wall for [`SemidiscretizationALE`](@ref): Lax-Friedrichs flux with the mirror state,
whose velocity relative to the wall is reflected. Viscous terms: Navier-Stokes flux from the
interior, no ECAV flux.
"""
struct BoundaryConditionALESlipWall end

"""
    BoundaryConditionALENoSlipWall()

Moving adiabatic no-slip wall for viscous runs of [`SemidiscretizationALE`](@ref). Inviscid part
as [`BoundaryConditionALESlipWall`](@ref); the Navier-Stokes gradient is lifted to the no-slip
state (wall velocity, interior density and pressure), the traction is taken from the interior,
and the energy flux is the wall work ẋ⋅(τn) (no heat flux). No ECAV flux.
"""
struct BoundaryConditionALENoSlipWall end

# Semidiscretization ----------------------------------------------------------------------

"""
    SemidiscretizationALE(mesh::ALEMesh2D, equations::CompressibleEulerEquations2D,
                          initial_condition; boundary_conditions = (;),
                          ecav = true, mu = nothing, prandtl = 0.72,
                          real_type = Float64, storage_type = Array,
                          backend = :auto)

Moving-mesh (ALE) weak-form LGL DGSEM with the local Lax-Friedrichs flux and the
entropy-correction artificial viscosity (ECAV) extended to moving meshes. The state vector holds
`(Ju, J)` at every node; `J` is advanced with the discrete GCL by the time integrator.

`boundary_conditions` is a `NamedTuple` with entries `x_neg`, `x_pos`, `y_neg`, `y_pos` for the
non-periodic directions. Passing a viscosity `mu` adds the compressible Navier-Stokes terms.

GPUs: pass a GPU array type as `storage_type` (e.g. `CuArray`, or `MtlArray` with
`real_type = Float32` on Apple GPUs); the state vector, the geometry and all work arrays then live
on the device and the right-hand side runs as KernelAbstractions.jl kernels. Use a `tspan` of the
same real type. `backend = :auto` picks `Threads.@threads` for `Array` storage and the
KernelAbstractions.jl backend of the storage type otherwise; passing a backend (e.g.
`KernelAbstractions.CPU()`) forces the kernels.

See `examples/ale_2d_dgsem/` and the module notes at the top of this file.
"""
struct SemidiscretizationALE{Mesh, Equations, Basis, InitialCondition, BoundaryConditions,
                             Cache, Motion, Backend}
    mesh::Mesh
    equations::Equations
    basis::Basis
    initial_condition::InitialCondition
    boundary_conditions::BoundaryConditions
    ecav::Bool
    viscous::Bool
    mu::Float64
    prandtl::Float64
    cache::Cache
    motion::Motion      # `mesh.motion` with parameters in the real type of the cache
    backend::Backend    # `nothing` (`Threads.@threads`) or a KernelAbstractions.jl backend
end

function SemidiscretizationALE(mesh::ALEMesh2D, equations::CompressibleEulerEquations2D,
                               initial_condition; boundary_conditions = (;),
                               ecav = true, mu = nothing, prandtl = 0.72,
                               real_type = Float64, storage_type = Array,
                               backend = :auto)
    for (dir, per) in enumerate(mesh.periodicity)
        names = dir == 1 ? (:x_neg, :x_pos) : (:y_neg, :y_pos)
        for name in names
            if !per && !haskey(boundary_conditions, name)
                throw(ArgumentError("direction $dir is not periodic: boundary condition `$name` required"))
            end
        end
    end
    # equations in the real type of the semidiscretization (e.g. `Float32` on GPUs)
    equations = similar(equations, real_type)
    basis = LobattoLegendreBasis(mesh.polydeg)
    cache = create_cache_ale(mesh, basis, real_type, storage_type)
    if backend === :auto
        backend = cache.u isa Array ? nothing : get_backend(cache.u)
    end
    viscous = mu !== nothing
    return SemidiscretizationALE(mesh, equations, basis, initial_condition,
                                 boundary_conditions, ecav, viscous,
                                 viscous ? Float64(mu) : 0.0, Float64(prandtl), cache,
                                 ale_convert_motion(mesh.motion, real_type), backend)
end

function Base.show(io::IO, semi::SemidiscretizationALE)
    print(io, "SemidiscretizationALE(", semi.mesh, ", ", semi.equations, ", ecav = ",
          semi.ecav, ", viscous = ", semi.viscous, ", real_type = ", real(semi),
          ", backend = ", semi.backend === nothing ? "threads" : semi.backend, ")")
end

nvariables_ale(semi::SemidiscretizationALE) = nvariables(semi.equations) + 1
Base.real(semi::SemidiscretizationALE) = eltype(semi.cache.x)

# host <-> device copies (no copy for CPU arrays)
ale_to_host(A::Array) = A
ale_to_host(A::AbstractArray) = Array(A)
ale_to_host(A::Tuple) = map(ale_to_host, A)
ale_to_host(A::NamedTuple) = map(ale_to_host, A)
ale_to_host(x) = x
function ale_to_device(template, A::AbstractArray)
    B = similar(template, eltype(A), size(A))
    copyto!(B, A)
    return B
end

# names of the cache entries that are not device arrays (not passed to the kernels)
const ALE_HOST_ENTRIES = (:nodes_host, :weights_host, :diagnostics)
ale_kernel_cache(cache) = Base.structdiff(cache, NamedTuple{ALE_HOST_ENTRIES})

function create_cache_ale(mesh::ALEMesh2D, basis, RealT = Float64, storage_type = Array)
    Kx, Ky = mesh.cells_per_dimension
    N = mesh.polydeg
    n = N + 1
    nodes = Vector{Float64}(basis.nodes)
    weights = Vector{Float64}(basis.weights)
    D = Matrix{Float64}(basis.derivative_matrix)
    # weak-form operator M⁻¹ Dᵀ M
    Dhat = [D[k, i] * weights[k] / weights[i] for i in 1:n, k in 1:n]

    # reference coordinates; shared face nodes bit-identical (across a seam only with wrap_seam)
    X = Array{Float64}(undef, 2, n, n, Kx, Ky)
    for b in 1:Ky, a in 1:Kx, j in 1:n, i in 1:n
        ms = (a - 1) + (nodes[i] + 1) / 2
        me = (b - 1) + (nodes[j] + 1) / 2
        if mesh.wrap_seam[1] && ms >= Kx
            ms -= Kx
        end
        if mesh.wrap_seam[2] && me >= Ky
            me -= Ky
        end
        Xn = mesh.reference_mapping(ms / Kx, me / Ky)
        X[1, i, j, a, b] = Xn[1]
        X[2, i, j, a, b] = Xn[2]
    end

    # device arrays of the real type `RealT`, initialized with zeros
    template = storage_type{RealT}(undef, 0)
    function dev(dims...)
        A = similar(template, RealT, dims)
        fill!(A, zero(RealT))
        return A
    end
    host2dev(A) = ale_to_device(template, Array{RealT}(A))

    nv = 4
    node_vec(m) = dev(m, n, n, Kx, Ky)
    elem() = dev(Kx, Ky)
    face_vec(m) = (dev(m, n, Kx + 1, Ky), dev(m, n, Kx, Ky + 1))
    face_sca() = (dev(n, Kx + 1, Ky), dev(n, Kx, Ky + 1))
    cache = (; weights = host2dev(weights), D = host2dev(D), Dhat = host2dev(Dhat),
             X = host2dev(X),
             x = node_vec(2), xdot = node_vec(2), Ja1 = node_vec(2), Ja2 = node_vec(2),
             Jdot = dev(n, n, Kx, Ky),
             u = node_vec(nv), v = node_vec(nv), g1 = node_vec(nv), g2 = node_vec(nv),
             R = node_vec(nv), Jth1 = node_vec(nv), Jth2 = node_vec(nv),
             Jns1 = node_vec(nv), Jns2 = node_vec(nv),
             st1 = node_vec(nv), st2 = node_vec(nv), ste1 = node_vec(nv),
             ste2 = node_vec(nv), visc = node_vec(nv),
             # faces: direction 1 has (Kx + 1) x Ky faces, direction 2 Kx x (Ky + 1)
             gstar = face_vec(nv), vstar = face_vec(nv), normal = face_vec(2),
             phi_minus = face_sca(),   # Φ seen from the - element
             phi_plus = face_sca(),    # Φ seen from the + element
             abs_minus = face_sca(), abs_plus = face_sca(), face_production = face_sca(),
             vwall = face_vec(nv), sbnd = face_vec(nv),
             delta = elem(), scale = elem(), dissipation = elem(), eps = elem(),
             lam_k = elem(), dtd_k = elem(),
             # CPU-only entries (see `ALE_HOST_ENTRIES`)
             nodes_host = nodes, weights_host = weights,
             diagnostics = Dict{Symbol, Any}())
    return cache
end

# number of faces and neighbours along a direction
@inline ale_nfaces(K, periodic) = periodic ? K : K + 1
@inline function ale_minus_element(f, K, periodic)  # element on the - side of face f
    f > 1 && return f - 1
    return periodic ? K : 0
end
@inline ale_plus_element(f, K, periodic) = f <= K ? f : 0  # element on the + side of face f
@inline ale_plus_face(a, K, periodic) = (periodic && a == K) ? 1 : a + 1

# Loops over elements, face nodes and boundary nodes --------------------------------------
#
# `op` is a singleton selecting the method of `ale_element!(op, a, b, args...)`,
# `ale_face_node!(op, l, f, o, args...)` or `ale_boundary_node!(op, l, o, args...)`.

function ale_foreach_element!(::Nothing, op, Kx, Ky, args)
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        ale_element!(op, a, b, args...)
    end
    return nothing
end

function ale_foreach_element!(backend, op, Kx, Ky, args)
    kernel! = ale_element_KAkernel!(backend)
    kernel!(op, Kx, args, ndrange = Kx * Ky)
    return nothing
end

@kernel function ale_element_KAkernel!(op, Kx, args)
    e = @index(Global)
    a = (e - 1) % Kx + 1
    b = (e - 1) ÷ Kx + 1
    ale_element!(op, a, b, args...)
end

# all nodes `l` of the faces `f` along direction `dir` in the row/column `o`
function ale_foreach_face_node!(::Nothing, op, n, nf, Ko, args)
    Threads.@threads :static for o in 1:Ko
        for f in 1:nf, l in 1:n
            ale_face_node!(op, l, f, o, args...)
        end
    end
    return nothing
end

function ale_foreach_face_node!(backend, op, n, nf, Ko, args)
    kernel! = ale_face_node_KAkernel!(backend)
    kernel!(op, args, ndrange = (n, nf, Ko))
    return nothing
end

@kernel function ale_face_node_KAkernel!(op, args)
    l, f, o = @index(Global, NTuple)
    ale_face_node!(op, l, f, o, args...)
end

# all nodes `l` of the boundary faces in the rows/columns `o` of one side of a direction
function ale_foreach_boundary_node!(::Nothing, op, n, Ko, args)
    Threads.@threads :static for o in 1:Ko
        for l in 1:n
            ale_boundary_node!(op, l, o, args...)
        end
    end
    return nothing
end

function ale_foreach_boundary_node!(backend, op, n, Ko, args)
    kernel! = ale_boundary_node_KAkernel!(backend)
    kernel!(op, args, ndrange = (n, Ko))
    return nothing
end

@kernel function ale_boundary_node_KAkernel!(op, args)
    l, o = @index(Global, NTuple)
    ale_boundary_node!(op, l, o, args...)
end

struct ALEOpGeometry end
struct ALEOpVolume end
struct ALEOpResidual end
struct ALEOpGradient end
struct ALEOpCoefficient end
struct ALEOpViscousDivergence end
struct ALEOpAssemble end
struct ALEOpMaxDt end
struct ALEOpSurfaceFlux end
struct ALEOpLiftGradient end
struct ALEOpLiftViscousFlux end
struct ALEOpLiftNoSlipGradient end

"""
    compute_coefficients(t, semi::SemidiscretizationALE)

State vector `(Ju, J)` of the initial condition at time `t`, with `J` from the mesh geometry.
"""
function compute_coefficients(t, semi::SemidiscretizationALE)
    (; mesh, equations, cache) = semi
    update_geometry_ale!(semi, t)
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    RealT = real(semi)
    x = ale_to_host(cache.x)
    D = ale_to_host(cache.D)
    u = zeros(RealT, nv + 1, n, n, Kx, Ky)
    for b in 1:Ky, a in 1:Kx, j in 1:n, i in 1:n
        Jg = jacobian_geometric_ale(D, x, i, j, a, b)
        xn = SVector(x[1, i, j, a, b], x[2, i, j, a, b])
        u0 = semi.initial_condition(xn, t, equations)
        for c in 1:nv
            u[c, i, j, a, b] = Jg * u0[c]
        end
        u[nv + 1, i, j, a, b] = Jg
    end
    return ale_to_device(cache.u, vec(u))
end

"""
    semidiscretize(semi::SemidiscretizationALE, tspan)

ODE problem for the moving-mesh semidiscretization; the state vector holds `(Ju, J)`.
"""
function semidiscretize(semi::SemidiscretizationALE, tspan)
    u0 = compute_coefficients(first(tspan), semi)
    return ODEProblem(rhs_ale!, u0, tspan, semi)
end

@inline function wrap_array_ale(u_ode, semi::SemidiscretizationALE)
    Kx, Ky = semi.mesh.cells_per_dimension
    n = semi.mesh.polydeg + 1
    return reshape(u_ode, nvariables_ale(semi), n, n, Kx, Ky)
end

# Geometry --------------------------------------------------------------------------------

@inline function jacobian_geometric_ale(D, x, i, j, a, b)
    n = size(D, 1)
    xr = xs = yr = ys = zero(eltype(x))
    for k in 1:n
        xr += D[i, k] * x[1, k, j, a, b]
        yr += D[i, k] * x[2, k, j, a, b]
        xs += D[j, k] * x[1, i, k, a, b]
        ys += D[j, k] * x[2, i, k, a, b]
    end
    return xr * ys - xs * yr
end

# node positions, velocities, metric terms Ja¹, Ja² and the GCL rate at time t
function update_geometry_ale!(semi::SemidiscretizationALE, t)
    (; mesh, cache, motion) = semi
    params = ale_motion_parameters(motion, real(semi)(t))
    Kx, Ky = mesh.cells_per_dimension
    ale_foreach_element!(semi.backend, ALEOpGeometry(), Kx, Ky,
                         (ale_kernel_cache(cache), ale_kernel_motion(motion), params))
    return nothing
end

@inline function ale_element!(::ALEOpGeometry, a, b, cache, motion, params)
    (; X, x, xdot, Ja1, Ja2, Jdot, D) = cache
    n = size(D, 1)
    RealT = eltype(x)
    @inbounds for j in 1:n, i in 1:n
        xn, xd = ale_motion_node(motion, SVector(X[1, i, j, a, b], X[2, i, j, a, b]),
                                 params)
        x[1, i, j, a, b] = xn[1]
        x[2, i, j, a, b] = xn[2]
        xdot[1, i, j, a, b] = xd[1]
        xdot[2, i, j, a, b] = xd[2]
    end
    # D annihilates constants: differentiate coordinates relative to a node of the element, so
    # that the round-off of the metric terms is relative to the element size, not to |x|
    @inbounds x0 = x[1, 1, 1, a, b]
    @inbounds y0 = x[2, 1, 1, a, b]
    @inbounds for j in 1:n, i in 1:n
        xr = xs = yr = ys = zero(RealT)
        for k in 1:n
            xr += D[i, k] * (x[1, k, j, a, b] - x0)
            yr += D[i, k] * (x[2, k, j, a, b] - y0)
            xs += D[j, k] * (x[1, i, k, a, b] - x0)
            ys += D[j, k] * (x[2, i, k, a, b] - y0)
        end
        Ja1[1, i, j, a, b] = ys
        Ja1[2, i, j, a, b] = -xs
        Ja2[1, i, j, a, b] = -yr
        Ja2[2, i, j, a, b] = xr
    end
    @inbounds for j in 1:n, i in 1:n
        s = zero(RealT)
        for k in 1:n
            s += D[i, k] * (Ja1[1, k, j, a, b] * xdot[1, k, j, a, b] +
                  Ja1[2, k, j, a, b] * xdot[2, k, j, a, b])
            s += D[j, k] * (Ja2[1, i, k, a, b] * xdot[1, i, k, a, b] +
                  Ja2[2, i, k, a, b] * xdot[2, i, k, a, b])
        end
        Jdot[i, j, a, b] = s
    end
    return nothing
end

# Pointwise helpers (compressible Euler) ----------------------------------------------------

@inline ale_get(A, i, j, a, b) = SVector(A[1, i, j, a, b], A[2, i, j, a, b],
                                         A[3, i, j, a, b], A[4, i, j, a, b])
@inline ale_get2(A, i, j, a, b) = SVector(A[1, i, j, a, b], A[2, i, j, a, b])
@inline function ale_set!(A, val, i, j, a, b)
    for c in eachindex(val)
        A[c, i, j, a, b] = val[c]
    end
    return nothing
end

# face trace index (i, j) of node `l` on the side `side` (1 = -, 2 = +) of direction `dir`
@inline function ale_trace_index(dir, side, l, n)
    k = side == 1 ? 1 : n
    return dir == 1 ? (k, l) : (l, k)
end

# relative threshold below which a negative cell entropy residual counts as round-off:
# 1e-13 in double precision. In lower precision the round-off of δ_k / scale_k is about
# eps(RealT) (measured for the density wave in single precision on 16² to 256² meshes: at most
# 0.8 eps, independent of the mesh size since the metric terms are computed in element-local
# coordinates), so 4 eps(RealT) is used.
@inline ale_roundoff_tolerance(::Type{Float64}) = 1.0e-13
@inline ale_roundoff_tolerance(::Type{RealT}) where {RealT} = 4 * eps(RealT)

# ALE flux in the scaled normal direction n with normal mesh speed ν
@inline function flux_ale(u, n, nu, equations::CompressibleEulerEquations2D)
    return flux(u, n, equations) - nu * u
end

@inline function flux_lax_friedrichs_ale(uL, uR, n, nu,
                                         equations::CompressibleEulerEquations2D)
    nn = sqrt(n[1]^2 + n[2]^2)
    function lam(u)
        rho, v1, v2, p = cons2prim(u, equations)
        return abs(n[1] * v1 + n[2] * v2 - nu) + sqrt(equations.gamma * p / rho) * nn
    end
    lambda = max(lam(uL), lam(uR))
    return 0.5f0 * (flux_ale(uL, n, nu, equations) + flux_ale(uR, n, nu, equations)) -
           0.5f0 * lambda * (uR - uL)
end

# entropy potentials of the Euler pair U = -ρs/(γ-1): φ = v⋅u - U = ρ, ψ = ρ𝐯
@inline entropy_potential_phi_ale(u, ::CompressibleEulerEquations2D) = u[1]
@inline entropy_potential_psi_ale(u, ::CompressibleEulerEquations2D) = SVector(u[2], u[3])

# ∂u/∂v (symmetric positive definite)
@inline function dudv_ale(u, equations::CompressibleEulerEquations2D)
    rho, v1, v2, p = cons2prim(u, equations)
    E = u[4]
    H = (E + p) / rho
    a2 = equations.gamma * p / rho
    return SMatrix{4, 4}(rho, rho * v1, rho * v2, E,
                         rho * v1, rho * v1^2 + p, rho * v1 * v2, rho * v1 * H,
                         rho * v2, rho * v1 * v2, rho * v2^2 + p, rho * v2 * H,
                         E, rho * v1 * H, rho * v2 * H,
                         rho * H^2 - a2 * p * equations.inv_gamma_minus_one)
end

@inline function mirror_state_ale(u, n, xd, equations::CompressibleEulerEquations2D)
    rho, v1, v2, p = cons2prim(u, equations)
    nn = sqrt(n[1]^2 + n[2]^2)
    nx, ny = n[1] / nn, n[2] / nn
    vr = (v1 - xd[1]) * nx + (v2 - xd[2]) * ny
    g1, g2 = v1 - 2 * vr * nx, v2 - 2 * vr * ny
    return prim2cons(SVector(rho, g1, g2, p), equations)
end

@inline function noslip_state_ale(u, xd, equations::CompressibleEulerEquations2D)
    rho, _, _, p = cons2prim(u, equations)
    return prim2cons(SVector(rho, xd[1], xd[2], p), equations)
end

# physical Navier-Stokes flux from the conservative gradients gx = ∂u/∂x, gy = ∂u/∂y
@inline function navier_stokes_flux_ale(u, gx, gy, mu, kappa,
                                        equations::CompressibleEulerEquations2D)
    rho, v1, v2, p = cons2prim(u, equations)
    T = p / rho
    function prim_grad(g)
        dv1 = (g[2] - v1 * g[1]) / rho
        dv2 = (g[3] - v2 * g[1]) / rho
        dp = (equations.gamma - 1) *
             (g[4] - 0.5f0 * g[1] * (v1^2 + v2^2) - rho * (v1 * dv1 + v2 * dv2))
        return dv1, dv2, (dp - T * g[1]) / rho
    end
    v1x, v2x, Tx = prim_grad(gx)
    v1y, v2y, Ty = prim_grad(gy)
    txx = mu * (4 * v1x - 2 * v2y) / 3
    tyy = mu * (4 * v2y - 2 * v1x) / 3
    txy = mu * (v1y + v2x)
    Fx = SVector(zero(rho), txx, txy, v1 * txx + v2 * txy + kappa * Tx)
    Fy = SVector(zero(rho), txy, tyy, v1 * txy + v2 * tyy + kappa * Ty)
    return Fx, Fy
end

ale_boundary_name(dir, side) = dir == 1 ? (side == 1 ? :x_neg : :x_pos) :
                               (side == 1 ? :y_neg : :y_pos)

@inline function ale_boundary_ghost(bc::BoundaryConditionALEFarField, u, x, n, xd, t,
                                    equations)
    return bc.state(x, t, equations)
end
@inline function ale_boundary_ghost(::Union{BoundaryConditionALESlipWall,
                                            BoundaryConditionALENoSlipWall},
                                    u, x, n, xd, t, equations)
    return mirror_state_ale(u, n, xd, equations)
end
# periodic directions have no boundary (never called, but compiled in the GPU kernels)
@inline ale_boundary_ghost(::Nothing, u, x, n, xd, t, equations) = u

# viscosity and heat conductivity in the real type of the semidiscretization
function ale_viscous_parameters(semi::SemidiscretizationALE)
    (; equations) = semi
    RealT = real(semi)
    mu = semi.mu
    kappa = mu * equations.gamma * equations.inv_gamma_minus_one / semi.prandtl
    return RealT(mu), RealT(kappa)
end

# Right-hand side ---------------------------------------------------------------------------

"""
    rhs_ale!(du_ode, u_ode, semi::SemidiscretizationALE, t; record = false)

Moving-mesh right-hand side for `(Ju, J)`. With `record = true` the cell entropy residuals, ECAV
coefficients and the terms of the semi-discrete entropy budget are stored in
`semi.cache.diagnostics`.
"""
function rhs_ale!(du_ode, u_ode, semi::SemidiscretizationALE, t; record = false)
    (; mesh, equations, cache, backend) = semi
    Kx, Ky = mesh.cells_per_dimension
    q = wrap_array_ale(u_ode, semi)
    dq = wrap_array_ale(du_ode, semi)
    kc = ale_kernel_cache(cache)

    update_geometry_ale!(semi, t)

    # ---- nodal states, entropy variables and contravariant ALE fluxes; weak-form volume term
    ale_foreach_element!(backend, ALEOpVolume(), Kx, Ky, (kc, q, equations))

    # ---- surface fluxes (LLF in ALE form), face entropy fluxes Φ, face production
    for dir in 1:2
        surface_fluxes_ale!(semi, dir, t)
    end

    # ---- cell entropy residual δ_k and its round-off scale
    ale_foreach_element!(backend, ALEOpResidual(), Kx, Ky,
                         (kc, q, equations, mesh.periodicity, Kx, Ky))

    need_gradient = semi.ecav || semi.viscous || record
    if need_gradient
        viscous_terms_ale!(semi, q)
    else
        fill!(cache.visc, 0)
        fill!(cache.eps, 0)
    end

    # ---- assemble
    ale_foreach_element!(backend, ALEOpAssemble(), Kx, Ky, (kc, dq))

    if record
        record_budget_ale!(semi, q, dq)
    end
    return nothing
end

@inline function ale_element!(::ALEOpVolume, a, b, cache, q, equations)
    (; Dhat, xdot, Ja1, Ja2, u, v, g1, g2, R) = cache
    n = size(Dhat, 1)
    nv = 4
    @inbounds for j in 1:n, i in 1:n
        J = q[nv + 1, i, j, a, b]
        un = SVector(q[1, i, j, a, b], q[2, i, j, a, b], q[3, i, j, a, b],
                     q[4, i, j, a, b]) / J
        ale_set!(u, un, i, j, a, b)
        ale_set!(v, cons2entropy(un, equations), i, j, a, b)
        xd = ale_get2(xdot, i, j, a, b)
        n1 = ale_get2(Ja1, i, j, a, b)
        n2 = ale_get2(Ja2, i, j, a, b)
        ale_set!(g1, flux_ale(un, n1, dot(n1, xd), equations), i, j, a, b)
        ale_set!(g2, flux_ale(un, n2, dot(n2, xd), equations), i, j, a, b)
    end
    @inbounds for j in 1:n, i in 1:n
        r = zero(SVector{4, eltype(R)})
        for k in 1:n
            r = r + Dhat[i, k] * ale_get(g1, k, j, a, b) +
                Dhat[j, k] * ale_get(g2, i, k, a, b)
        end
        ale_set!(R, r, i, j, a, b)
    end
    return nothing
end

@inline function ale_element!(::ALEOpResidual, a, b, cache, q, equations, periodicity,
                              Kx, Ky)
    (; weights, v, R, u, Jdot, delta, scale, phi_plus, phi_minus, abs_plus,
    abs_minus) = cache
    w = weights
    n = length(w)
    nv = 4
    d = zero(eltype(delta))
    s = zero(eltype(delta))
    @inbounds for j in 1:n, i in 1:n
        vn = ale_get(v, i, j, a, b)
        rn = ale_get(R, i, j, a, b)
        un = ale_get(u, i, j, a, b)
        phi = entropy_potential_phi_ale(un, equations)
        J = q[nv + 1, i, j, a, b]
        d -= w[i] * w[j] * (dot(vn, rn) - phi * Jdot[i, j, a, b])
        s += w[i] * w[j] * (sum(abs.(vn .* rn)) + abs(phi * Jdot[i, j, a, b]) +
              J * abs(entropy_math(un, equations)))
    end
    # faces: direction 1 (- face index a, + face index plus_face), direction 2 likewise
    @inbounds for dir in 1:2
        K, idx = dir == 1 ? (Kx, a) : (Ky, b)
        per = periodicity[dir]
        fm = idx
        fp = ale_plus_face(idx, K, per)
        for l in 1:n
            if dir == 1
                d += w[l] * phi_plus[1][l, fm, b] -
                     w[l] * phi_minus[1][l, fp, b]
                s += w[l] * (abs_plus[1][l, fm, b] + abs_minus[1][l, fp, b])
            else
                d += w[l] * phi_plus[2][l, a, fm] -
                     w[l] * phi_minus[2][l, a, fp]
                s += w[l] * (abs_plus[2][l, a, fm] + abs_minus[2][l, a, fp])
            end
        end
    end
    @inbounds delta[a, b] = d
    @inbounds scale[a, b] = s
    return nothing
end

@inline function ale_element!(::ALEOpAssemble, a, b, cache, dq)
    (; R, visc, Jdot) = cache
    n = size(Jdot, 1)
    nv = 4
    @inbounds for j in 1:n, i in 1:n
        for c in 1:nv
            dq[c, i, j, a, b] = R[c, i, j, a, b] + visc[c, i, j, a, b]
        end
        dq[nv + 1, i, j, a, b] = Jdot[i, j, a, b]
    end
    return nothing
end

# boundary conditions of the - and + boundaries of a direction (`nothing` if periodic); the
# kernels receive them as arguments so that they are specialized on the boundary types
function ale_direction_bcs(semi, dir)
    semi.mesh.periodicity[dir] && return nothing, nothing
    bcs = semi.boundary_conditions
    return bcs[ale_boundary_name(dir, 1)], bcs[ale_boundary_name(dir, 2)]
end

# geometry of the faces along direction `dir`: (K, Ko, periodic, number of faces)
function ale_direction_sizes(mesh, dir)
    Kx, Ky = mesh.cells_per_dimension
    per = mesh.periodicity[dir]
    K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
    return K, Ko, per, ale_nfaces(K, per)
end

function surface_fluxes_ale!(semi, dir, t)
    (; mesh, equations, cache) = semi
    bcm, bcp = ale_direction_bcs(semi, dir)
    K, Ko, per, nf = ale_direction_sizes(mesh, dir)
    n = mesh.polydeg + 1
    c = cache
    face = (; gstar = c.gstar[dir], vstar = c.vstar[dir], normal = c.normal[dir],
            phi_minus = c.phi_minus[dir], phi_plus = c.phi_plus[dir],
            abs_minus = c.abs_minus[dir], abs_plus = c.abs_plus[dir],
            fprod = c.face_production[dir], Ja = dir == 1 ? c.Ja1 : c.Ja2)
    ale_foreach_face_node!(semi.backend, ALEOpSurfaceFlux(), n, nf, Ko,
                           (ale_kernel_cache(cache), face, dir, K, per, equations,
                            real(semi)(t), bcm, bcp))
    return nothing
end

@inline function ale_face_node!(::ALEOpSurfaceFlux, l, f, o, cache, face, dir, K, per,
                                equations, t, bcm, bcp)
    (; weights, x, xdot, u, v, R) = cache
    (; gstar, vstar, normal, phi_minus, phi_plus, abs_minus, abs_plus, fprod, Ja) = face
    w = weights
    n = length(w)
    em = ale_minus_element(f, K, per)
    ep = ale_plus_element(f, K, per)
    # (a, b) and trace node (i, j) of the - and + elements
    am, bm = dir == 1 ? (em, o) : (o, em)
    im, jm = ale_trace_index(dir, 2, l, n)
    ap, bp = dir == 1 ? (ep, o) : (o, ep)
    ip, jp = ale_trace_index(dir, 1, l, n)
    fa, fb = dir == 1 ? (f, o) : (o, f)
    @inbounds begin
        # normal and mesh velocity from the - element (from the + element at a - boundary)
        if em > 0
            nrm = ale_get2(Ja, im, jm, am, bm)
            xd = ale_get2(xdot, im, jm, am, bm)
            xf = ale_get2(x, im, jm, am, bm)
        else
            nrm = ale_get2(Ja, ip, jp, ap, bp)
            xd = ale_get2(xdot, ip, jp, ap, bp)
            xf = ale_get2(x, ip, jp, ap, bp)
        end
        nu = dot(nrm, xd)
        normal[1, l, fa, fb] = nrm[1]
        normal[2, l, fa, fb] = nrm[2]

        if em > 0 && ep > 0                    # interior face
            uL = ale_get(u, im, jm, am, bm)
            uR = ale_get(u, ip, jp, ap, bp)
            gs = flux_lax_friedrichs_ale(uL, uR, nrm, nu, equations)
            vL = ale_get(v, im, jm, am, bm)
            vR = ale_get(v, ip, jp, ap, bp)
            psiL = entropy_potential_psi_ale(uL, equations)
            psiR = entropy_potential_psi_ale(uR, equations)
            phL = entropy_potential_phi_ale(uL, equations)
            phR = entropy_potential_phi_ale(uR, equations)
            phi_minus[l, fa, fb] = dot(vL, gs) - dot(psiL, nrm) + nu * phL
            phi_plus[l, fa, fb] = dot(vR, gs) - dot(psiR, nrm) + nu * phR
            abs_minus[l, fa, fb] = sum(abs.(vL .* gs)) + abs(dot(psiL, nrm)) +
                                   abs(nu * phL)
            abs_plus[l, fa, fb] = sum(abs.(vR .* gs)) + abs(dot(psiR, nrm)) +
                                  abs(nu * phR)
            fprod[l, fa, fb] = dot(vR - vL, gs) - dot(psiR - psiL, nrm) +
                               nu * (phR - phL)
            vs = 0.5f0 * (vL + vR)
            for c in 1:4
                gstar[c, l, fa, fb] = gs[c]
                vstar[c, l, fa, fb] = vs[c]
                R[c, im, jm, am, bm] -= gs[c] / w[n]
                R[c, ip, jp, ap, bp] += gs[c] / w[1]
            end
        elseif ep > 0                           # - boundary: the + element is inside
            uR = ale_get(u, ip, jp, ap, bp)
            ghost = ale_boundary_ghost(bcm, uR, xf, nrm, xd, t, equations)
            gs = flux_lax_friedrichs_ale(ghost, uR, nrm, nu, equations)
            vR = ale_get(v, ip, jp, ap, bp)
            psiR = entropy_potential_psi_ale(uR, equations)
            phR = entropy_potential_phi_ale(uR, equations)
            phi_minus[l, fa, fb] = 0
            abs_minus[l, fa, fb] = 0
            phi_plus[l, fa, fb] = dot(vR, gs) - dot(psiR, nrm) + nu * phR
            abs_plus[l, fa, fb] = sum(abs.(vR .* gs)) + abs(dot(psiR, nrm)) +
                                  abs(nu * phR)
            fprod[l, fa, fb] = 0
            for c in 1:4
                gstar[c, l, fa, fb] = gs[c]
                vstar[c, l, fa, fb] = vR[c]
                R[c, ip, jp, ap, bp] += gs[c] / w[1]
            end
        else                                    # + boundary: the - element is inside
            uL = ale_get(u, im, jm, am, bm)
            ghost = ale_boundary_ghost(bcp, uL, xf, nrm, xd, t, equations)
            gs = flux_lax_friedrichs_ale(uL, ghost, nrm, nu, equations)
            vL = ale_get(v, im, jm, am, bm)
            psiL = entropy_potential_psi_ale(uL, equations)
            phL = entropy_potential_phi_ale(uL, equations)
            phi_minus[l, fa, fb] = dot(vL, gs) - dot(psiL, nrm) + nu * phL
            abs_minus[l, fa, fb] = sum(abs.(vL .* gs)) + abs(dot(psiL, nrm)) +
                                   abs(nu * phL)
            phi_plus[l, fa, fb] = 0
            abs_plus[l, fa, fb] = 0
            fprod[l, fa, fb] = 0
            for c in 1:4
                gstar[c, l, fa, fb] = gs[c]
                vstar[c, l, fa, fb] = vL[c]
                R[c, im, jm, am, bm] -= gs[c] / w[n]
            end
        end
    end
    return nothing
end

# BR1 gradient of v, ECAV coefficient, ECAV (+ Navier-Stokes) viscous term
function viscous_terms_ale!(semi, q)
    (; mesh, equations, cache, backend) = semi
    Kx, Ky = mesh.cells_per_dimension
    kc = ale_kernel_cache(cache)
    viscous = semi.viscous
    mu, kappa = ale_viscous_parameters(semi)
    tol = ale_roundoff_tolerance(real(semi))

    # ---- J θ = Σ_i Jaⁱ D_i v (strong derivative), then lift (v* - v) n at interior faces
    ale_foreach_element!(backend, ALEOpGradient(), Kx, Ky, (kc,))
    for dir in 1:2
        lift_gradient_ale!(semi, dir)
    end
    # Navier-Stokes gradient: the same, plus the lifting to the no-slip state at no-slip walls
    if viscous
        copyto!(cache.Jns1, cache.Jth1)
        copyto!(cache.Jns2, cache.Jth2)
        for dir in 1:2
            lift_noslip_gradient_ale!(semi, dir)
        end
    end

    # ---- dissipation D_k, ECAV coefficient, nodal viscous fluxes (contravariant)
    ale_foreach_element!(backend, ALEOpCoefficient(), Kx, Ky,
                         (kc, q, equations, semi.ecav, viscous, mu, kappa, tol))

    # ---- divergence of the viscous flux (strong form) plus lifting of (σ* - σ)⋅n
    ale_foreach_element!(backend, ALEOpViscousDivergence(), Kx, Ky, (kc,))
    for dir in 1:2
        lift_viscous_flux_ale!(semi, dir)
    end
    return nothing
end

@inline function ale_element!(::ALEOpGradient, a, b, cache)
    (; D, v, Ja1, Ja2, Jth1, Jth2) = cache
    n = size(D, 1)
    @inbounds for j in 1:n, i in 1:n
        dvr = zero(SVector{4, eltype(v)})
        dvs = zero(SVector{4, eltype(v)})
        for k in 1:n
            dvr = dvr + D[i, k] * ale_get(v, k, j, a, b)
            dvs = dvs + D[j, k] * ale_get(v, i, k, a, b)
        end
        ale_set!(Jth1, Ja1[1, i, j, a, b] * dvr + Ja2[1, i, j, a, b] * dvs, i, j, a, b)
        ale_set!(Jth2, Ja1[2, i, j, a, b] * dvr + Ja2[2, i, j, a, b] * dvs, i, j, a, b)
    end
    return nothing
end

@inline function ale_element!(::ALEOpCoefficient, a, b, cache, q, equations, ecav,
                              viscous, mu, kappa, tol)
    (; weights, Ja1, Ja2, u, Jth1, Jth2, Jns1, Jns2, st1, st2, ste1, ste2,
    delta, scale, dissipation, eps) = cache
    w = weights
    n = length(w)
    nv = 4
    RealT = eltype(eps)
    dk = zero(RealT)
    @inbounds for j in 1:n, i in 1:n
        J = q[nv + 1, i, j, a, b]
        un = ale_get(u, i, j, a, b)
        K = dudv_ale(un, equations)
        th1 = ale_get(Jth1, i, j, a, b) / J
        th2 = ale_get(Jth2, i, j, a, b) / J
        dk += w[i] * w[j] * J * (dot(th1, K * th1) + dot(th2, K * th2))
    end
    @inbounds begin
        dissipation[a, b] = dk
        need = -delta[a, b] > tol * scale[a, b] ? -delta[a, b] : zero(RealT)
    end
    epsk = dk > floatmin(RealT) ? need / dk : zero(RealT)
    ek = ecav ? epsk : zero(RealT)
    @inbounds eps[a, b] = ek
    @inbounds for j in 1:n, i in 1:n
        J = q[nv + 1, i, j, a, b]
        un = ale_get(u, i, j, a, b)
        K = dudv_ale(un, equations)
        sx = ek * (K * (ale_get(Jth1, i, j, a, b) / J))
        sy = ek * (K * (ale_get(Jth2, i, j, a, b) / J))
        n1 = ale_get2(Ja1, i, j, a, b)
        n2 = ale_get2(Ja2, i, j, a, b)
        ale_set!(ste1, n1[1] * sx + n1[2] * sy, i, j, a, b)
        ale_set!(ste2, n2[1] * sx + n2[2] * sy, i, j, a, b)
        if viscous
            gx = K * (ale_get(Jns1, i, j, a, b) / J)
            gy = K * (ale_get(Jns2, i, j, a, b) / J)
            Fx, Fy = navier_stokes_flux_ale(un, gx, gy, mu, kappa, equations)
            sx = sx + Fx
            sy = sy + Fy
        end
        ale_set!(st1, n1[1] * sx + n1[2] * sy, i, j, a, b)
        ale_set!(st2, n2[1] * sx + n2[2] * sy, i, j, a, b)
    end
    return nothing
end

@inline function ale_element!(::ALEOpViscousDivergence, a, b, cache)
    (; D, st1, st2, visc) = cache
    n = size(D, 1)
    @inbounds for j in 1:n, i in 1:n
        r = zero(SVector{4, eltype(visc)})
        for k in 1:n
            r = r + D[i, k] * ale_get(st1, k, j, a, b) + D[j, k] * ale_get(st2, i, k, a, b)
        end
        ale_set!(visc, r, i, j, a, b)
    end
    return nothing
end

function lift_gradient_ale!(semi, dir)
    (; mesh, cache) = semi
    K, Ko, per, nf = ale_direction_sizes(mesh, dir)
    n = mesh.polydeg + 1
    ale_foreach_face_node!(semi.backend, ALEOpLiftGradient(), n, nf, Ko,
                           (ale_kernel_cache(cache), cache.vstar[dir], cache.normal[dir],
                            dir, K, per))
    return nothing
end

@inline function ale_face_node!(::ALEOpLiftGradient, l, f, o, cache, vstar, normal, dir,
                                K, per)
    (; weights, v, Jth1, Jth2) = cache
    w = weights
    n = length(w)
    em = ale_minus_element(f, K, per)
    ep = ale_plus_element(f, K, per)
    (em > 0 && ep > 0) || return nothing       # v* = v at domain boundaries
    fa, fb = dir == 1 ? (f, o) : (o, f)
    am, bm = dir == 1 ? (em, o) : (o, em)
    ap, bp = dir == 1 ? (ep, o) : (o, ep)
    im, jm = ale_trace_index(dir, 2, l, n)
    ip, jp = ale_trace_index(dir, 1, l, n)
    @inbounds begin
        nrm = SVector(normal[1, l, fa, fb], normal[2, l, fa, fb])
        for c in 1:4
            vs = vstar[c, l, fa, fb]
            dm = (vs - v[c, im, jm, am, bm]) / w[n]
            dp = (vs - v[c, ip, jp, ap, bp]) / w[1]
            Jth1[c, im, jm, am, bm] += dm * nrm[1]
            Jth2[c, im, jm, am, bm] += dm * nrm[2]
            Jth1[c, ip, jp, ap, bp] -= dp * nrm[1]
            Jth2[c, ip, jp, ap, bp] -= dp * nrm[2]
        end
    end
    return nothing
end

function lift_noslip_gradient_ale!(semi, dir)
    (; mesh, equations, boundary_conditions, cache) = semi
    K, Ko, per, _ = ale_direction_sizes(mesh, dir)
    per && return nothing
    n = mesh.polydeg + 1
    for side in 1:2
        bc = boundary_conditions[ale_boundary_name(dir, side)]
        bc isa BoundaryConditionALENoSlipWall || continue
        ale_foreach_boundary_node!(semi.backend, ALEOpLiftNoSlipGradient(), n, Ko,
                                   (ale_kernel_cache(cache), cache.normal[dir],
                                    cache.vwall[dir], dir, side, K, equations))
    end
    return nothing
end

@inline function ale_boundary_node!(::ALEOpLiftNoSlipGradient, l, o, cache, normal, vwall,
                                    dir, side, K, equations)
    (; weights, v, u, xdot, Jns1, Jns2) = cache
    w = weights
    n = length(w)
    f = side == 1 ? 1 : K + 1
    e = side == 1 ? 1 : K
    a, b = dir == 1 ? (e, o) : (o, e)
    i, j = ale_trace_index(dir, side, l, n)
    fa, fb = dir == 1 ? (f, o) : (o, f)
    @inbounds begin
        nrm = SVector(normal[1, l, fa, fb], normal[2, l, fa, fb])
        un = ale_get(u, i, j, a, b)
        vw = cons2entropy(noslip_state_ale(un, ale_get2(xdot, i, j, a, b), equations),
                          equations)
        vin = ale_get(v, i, j, a, b)
        sgn = side == 1 ? -1 : 1
        wn = side == 1 ? w[1] : w[n]
        for c in 1:4
            vwall[c, l, fa, fb] = vw[c]
            Jns1[c, i, j, a, b] += sgn * (vw[c] - vin[c]) * nrm[1] / wn
            Jns2[c, i, j, a, b] += sgn * (vw[c] - vin[c]) * nrm[2] / wn
        end
    end
    return nothing
end

function lift_viscous_flux_ale!(semi, dir)
    (; mesh, cache) = semi
    bcm, bcp = ale_direction_bcs(semi, dir)
    K, Ko, per, nf = ale_direction_sizes(mesh, dir)
    n = mesh.polydeg + 1
    st, ste = dir == 1 ? (cache.st1, cache.ste1) : (cache.st2, cache.ste2)
    ale_foreach_face_node!(semi.backend, ALEOpLiftViscousFlux(), n, nf, Ko,
                           (ale_kernel_cache(cache), st, ste, cache.sbnd[dir], dir, K,
                            per, bcm, bcp))
    return nothing
end

@inline function ale_face_node!(::ALEOpLiftViscousFlux, l, f, o, cache, st, ste, sbnd, dir,
                                K, per, bcm, bcp)
    (; weights, xdot, visc) = cache
    w = weights
    n = length(w)
    em = ale_minus_element(f, K, per)
    ep = ale_plus_element(f, K, per)
    fa, fb = dir == 1 ? (f, o) : (o, f)
    @inbounds if em > 0 && ep > 0
        am, bm = dir == 1 ? (em, o) : (o, em)
        ap, bp = dir == 1 ? (ep, o) : (o, ep)
        im, jm = ale_trace_index(dir, 2, l, n)
        ip, jp = ale_trace_index(dir, 1, l, n)
        for c in 1:4
            sm = st[c, im, jm, am, bm]
            sp = st[c, ip, jp, ap, bp]
            ss = 0.5f0 * (sm + sp)
            visc[c, im, jm, am, bm] += (ss - sm) / w[n]
            visc[c, ip, jp, ap, bp] -= (ss - sp) / w[1]
        end
    else
        side = ep > 0 ? 1 : 2                # which side of its element the face is
        e = ep > 0 ? ep : em
        a, b = dir == 1 ? (e, o) : (o, e)
        i, j = ale_trace_index(dir, side, l, n)
        if side == 1
            ale_lift_boundary_viscous_flux!(visc, sbnd, st, ste, xdot, bcm, side, w[1],
                                            l, fa, fb, i, j, a, b)
        else
            ale_lift_boundary_viscous_flux!(visc, sbnd, st, ste, xdot, bcp, side, w[n],
                                            l, fa, fb, i, j, a, b)
        end
    end
    return nothing
end

# Navier-Stokes flux from the interior, no ECAV flux
@inline function ale_lift_boundary_viscous_flux!(visc, sbnd, st, ste, xdot, bc, side, wb,
                                                 l, fa, fb, i, j, a, b)
    @inbounds begin
        sb = ale_get(st, i, j, a, b) - ale_get(ste, i, j, a, b)
        if bc isa BoundaryConditionALENoSlipWall    # adiabatic: energy flux = wall work
            xd = ale_get2(xdot, i, j, a, b)
            sb = SVector(sb[1], sb[2], sb[3], xd[1] * sb[2] + xd[2] * sb[3])
        end
        for c in 1:4
            sbnd[c, l, fa, fb] = sb[c]
            if side == 1
                visc[c, i, j, a, b] -= (sb[c] - st[c, i, j, a, b]) / wb
            else
                visc[c, i, j, a, b] += (sb[c] - st[c, i, j, a, b]) / wb
            end
        end
    end
    return nothing
end

# Semi-discrete entropy budget: dS/dt + B - T = -Σ(δ + εD) + Σ π_f - NS dissipation
# (evaluated on the CPU, from host copies of the device arrays)
function record_budget_ale!(semi, q_dev, dq_dev)
    (; mesh, equations, boundary_conditions) = semi
    cache = ale_to_host(ale_kernel_cache(semi.cache))
    q = ale_to_host(q_dev)
    dq = ale_to_host(dq_dev)
    (; u, v, Jdot, delta, eps, dissipation, Jns1, Jns2, st1, st2, ste1, ste2) = cache
    w = semi.cache.weights_host
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    diag = semi.cache.diagnostics

    mu, kappa = ale_viscous_parameters(semi)
    viscous = semi.viscous
    # per-element partial sums (threaded), then reduced
    dS_k = zeros(Kx, Ky)
    S_k = zeros(Kx, Ky)
    ns_k = zeros(Kx, Ky)
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        dSe = Se = nse = 0.0
        @inbounds for j in 1:n, i in 1:n
            J = q[nv + 1, i, j, a, b]
            un = ale_get(u, i, j, a, b)
            vn = ale_get(v, i, j, a, b)
            rate = SVector(dq[1, i, j, a, b], dq[2, i, j, a, b], dq[3, i, j, a, b],
                           dq[4, i, j, a, b])
            dSe += w[i] * w[j] * (dot(vn, rate) - un[1] * Jdot[i, j, a, b])
            Se += w[i] * w[j] * J * entropy_math(un, equations)
            if viscous
                K = dudv_ale(un, equations)
                gx = K * (ale_get(Jns1, i, j, a, b) / J)
                gy = K * (ale_get(Jns2, i, j, a, b) / J)
                Fx, Fy = navier_stokes_flux_ale(un, gx, gy, mu, kappa, equations)
                nse += w[i] * w[j] *
                       (dot(ale_get(Jns1, i, j, a, b), Fx) +
                        dot(ale_get(Jns2, i, j, a, b), Fy))
            end
        end
        dS_k[a, b] = dSe
        S_k[a, b] = Se
        ns_k[a, b] = nse
    end
    dS = sum(dS_k)
    S = sum(S_k)
    ns_diss = sum(ns_k)

    face_prod = 0.0
    for fp in cache.face_production
        for idx in CartesianIndices(fp)
            face_prod += w[idx[1]] * fp[idx]
        end
    end
    # boundary entropy outflow B and viscous boundary terms T, per boundary
    B = Dict{Symbol, Float64}()
    T = Dict{Symbol, Float64}()
    for dir in 1:2
        mesh.periodicity[dir] && continue
        K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
        st, ste = dir == 1 ? (st1, ste1) : (st2, ste2)
        for side in 1:2
            name = ale_boundary_name(dir, side)
            bc = boundary_conditions[name]
            f = side == 1 ? 1 : K + 1
            e = side == 1 ? 1 : K
            Bs = 0.0
            Ts = 0.0
            for o in 1:Ko, l in 1:n
                fa, fb = dir == 1 ? (f, o) : (o, f)
                a, b = dir == 1 ? (e, o) : (o, e)
                i, j = ale_trace_index(dir, side, l, n)
                vn = ale_get(v, i, j, a, b)
                sb = SVector(cache.sbnd[dir][1, l, fa, fb], cache.sbnd[dir][2, l, fa, fb],
                             cache.sbnd[dir][3, l, fa, fb], cache.sbnd[dir][4, l, fa, fb])
                vs = vn
                if semi.viscous && bc isa BoundaryConditionALENoSlipWall
                    vs = SVector(cache.vwall[dir][1, l, fa, fb], cache.vwall[dir][2, l, fa, fb],
                                 cache.vwall[dir][3, l, fa, fb], cache.vwall[dir][4, l, fa, fb])
                end
                sns = ale_get(st, i, j, a, b) - ale_get(ste, i, j, a, b)
                if side == 2
                    Bs += w[l] * cache.phi_minus[dir][l, fa, fb]
                    Ts += w[l] * (dot(vn, sb) + dot(vs - vn, sns))
                else
                    Bs -= w[l] * cache.phi_plus[dir][l, fa, fb]
                    Ts -= w[l] * (dot(vn, sb) + dot(vs - vn, sns))
                end
            end
            B[name] = Bs
            T[name] = Ts
        end
    end
    cell_prod = sum(delta .+ eps .* dissipation)
    Bt = isempty(B) ? 0.0 : sum(values(B))
    Tt = isempty(T) ? 0.0 : sum(values(T))
    diag[:S] = S
    diag[:dSdt] = dS
    diag[:boundary_outflow] = B
    diag[:boundary_viscous] = T
    diag[:face_production] = face_prod
    diag[:max_face_production] = maximum(maximum, cache.face_production)
    diag[:cell_production] = cell_prod
    diag[:ecav_dissipation] = sum(eps .* dissipation)
    diag[:ns_dissipation] = ns_diss
    diag[:budget_residual] = dS + Bt - Tt - (-cell_prod + face_prod - ns_diss)
    diag[:min_margin] = minimum(delta .+ eps .* dissipation)
    diag[:max_eps] = maximum(eps)
    diag[:active_fraction] = count(>(0), eps) / length(eps)
    return nothing
end

# Utilities ----------------------------------------------------------------------------------

"""
    ale_diagnostics(semi::SemidiscretizationALE, u_ode, t)

Evaluate the right-hand side once with `record = true` and return the diagnostics dictionary:
total entropy `:S`, `:dSdt`, the budget terms, `:budget_residual`, `:max_eps`,
`:active_fraction` and `:min_margin` (smallest δ_k + ε_k D_k).
"""
function ale_diagnostics(semi::SemidiscretizationALE, u_ode, t)
    du = similar(u_ode)
    rhs_ale!(du, u_ode, semi, t; record = true)
    return copy(semi.cache.diagnostics)
end

"""
    ale_max_dt(semi::SemidiscretizationALE, u_ode, t, cfl)

Time step from the convective CFL condition (relative velocity) and the explicit diffusion limit
`0.2 h_k² / (ε_k + ν_k)` per element (ν_k from the physical viscosity in viscous runs). Uses the
ECAV coefficients of the last right-hand-side evaluation.
"""
function ale_max_dt(semi::SemidiscretizationALE, u_ode, t, cfl)
    (; mesh, equations, cache) = semi
    q = wrap_array_ale(u_ode, semi)
    Kx, Ky = mesh.cells_per_dimension
    RealT = real(semi)
    dr = RealT(minimum(diff(cache.nodes_host)))
    ale_foreach_element!(semi.backend, ALEOpMaxDt(), Kx, Ky,
                         (ale_kernel_cache(cache), q, equations, dr, semi.viscous,
                          RealT(semi.mu), RealT(semi.prandtl)))
    lam_max = maximum(cache.lam_k)
    dt_diff = minimum(cache.dtd_k)
    return RealT(min(cfl * dr / lam_max, dt_diff))
end

@inline function ale_element!(::ALEOpMaxDt, a, b, cache, q, equations, dr, viscous, mu,
                              prandtl)
    (; Ja1, Ja2, xdot, eps, lam_k, dtd_k) = cache
    n = size(xdot, 2)
    nv = 4
    RealT = eltype(lam_k)
    hk = typemax(RealT)
    rho_min = typemax(RealT)
    lam_max = zero(RealT)
    @inbounds for j in 1:n, i in 1:n
        J = q[nv + 1, i, j, a, b]
        un = SVector(q[1, i, j, a, b], q[2, i, j, a, b], q[3, i, j, a, b],
                     q[4, i, j, a, b]) / J
        rho, v1, v2, p = cons2prim(un, equations)
        c = sqrt(equations.gamma * p / rho)
        n1 = ale_get2(Ja1, i, j, a, b)
        n2 = ale_get2(Ja2, i, j, a, b)
        vr = SVector(v1, v2) - ale_get2(xdot, i, j, a, b)
        lam = (abs(dot(vr, n1)) + c * norm(n1) + abs(dot(vr, n2)) + c * norm(n2)) / J
        lam_max = max(lam_max, lam)
        hk = min(hk, dr * J / max(norm(n1), norm(n2)))
        rho_min = min(rho_min, rho)
    end
    @inbounds lam_k[a, b] = lam_max
    nu = viscous ?
         (mu / rho_min) * max(RealT(4) / 3, equations.gamma / prandtl) : zero(RealT)
    @inbounds diff_k = eps[a, b] + nu
    @inbounds dtd_k[a, b] = diff_k > 0 ? RealT(0.2) * hk^2 / diff_k : typemax(RealT)
    return nothing
end

"""
    ale_node_coordinates(semi::SemidiscretizationALE, t)

Node coordinates `x[1:2, i, j, a, b]` at time `t` (on the CPU).
"""
function ale_node_coordinates(semi::SemidiscretizationALE, t)
    update_geometry_ale!(semi, t)
    return Array(semi.cache.x)
end

"""
    ale_conservative_variables(semi::SemidiscretizationALE, u_ode)

Conservative variables `u = (Ju)/J` at the nodes, as an array `u[1:4, i, j, a, b]` (on the CPU).
"""
function ale_conservative_variables(semi::SemidiscretizationALE, u_ode)
    q = ale_to_host(wrap_array_ale(u_ode, semi))
    nv = nvariables(semi.equations)
    return q[1:nv, :, :, :, :] ./ q[(nv + 1):(nv + 1), :, :, :, :]
end

"""
    ale_l2_error(semi::SemidiscretizationALE, u_ode, t, exact; variable = 1)

Discrete L2 error `sqrt(Σ w J (u - u_exact)²)` of one conservative variable, with `J` the
GCL-advanced Jacobian.
"""
function ale_l2_error(semi::SemidiscretizationALE, u_ode, t, exact; variable = 1)
    (; mesh, equations, cache) = semi
    update_geometry_ale!(semi, t)
    q = ale_to_host(wrap_array_ale(u_ode, semi))
    x = ale_to_host(cache.x)
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    w = cache.weights_host
    err = 0.0
    for b in 1:Ky, a in 1:Kx, j in 1:n, i in 1:n
        J = q[nv + 1, i, j, a, b]
        ue = exact(ale_get2(x, i, j, a, b), t, equations)
        err += w[i] * w[j] * J * (q[variable, i, j, a, b] / J - ue[variable])^2
    end
    return sqrt(err)
end

"""
    ale_wall_loads(semi::SemidiscretizationALE, u_ode, t; boundary = :y_neg,
                   pivot = SVector(0.0, 0.0))

Force `(Fx, Fy)` exerted by the fluid on the wall `boundary` (pressure plus, in viscous runs, the
wall traction) and the moment about `pivot` in the counter-clockwise sense. Evaluates the
right-hand side once to obtain the wall traction; pass `evaluate = false` to reuse the last
evaluation instead (e.g. in a callback that runs after [`StepsizeCallbackALE`](@ref) at the same
state).
"""
function ale_wall_loads(semi::SemidiscretizationALE, u_ode, t; boundary = :y_neg,
                        pivot = SVector(0.0, 0.0), evaluate = true)
    (; mesh, equations, cache) = semi
    if evaluate
        du = similar(u_ode)
        rhs_ale!(du, u_ode, semi, t; record = false)
    end
    dir = boundary in (:x_neg, :x_pos) ? 1 : 2
    side = boundary in (:x_neg, :y_neg) ? 1 : 2
    Kx, Ky = mesh.cells_per_dimension
    K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
    n = mesh.polydeg + 1
    f = side == 1 ? 1 : K + 1
    e = side == 1 ? 1 : K
    sgn = side == 1 ? 1 : -1     # normal of a - face points into the fluid
    w = cache.weights_host
    normal = ale_to_host(cache.normal[dir])
    sbnd = ale_to_host(cache.sbnd[dir])
    u = ale_to_host(cache.u)
    x = ale_to_host(cache.x)
    Fx = Fy = Mz = 0.0
    for o in 1:Ko, l in 1:n
        fa, fb = dir == 1 ? (f, o) : (o, f)
        a, b = dir == 1 ? (e, o) : (o, e)
        i, j = ale_trace_index(dir, side, l, n)
        nrm = sgn * SVector(normal[1, l, fa, fb], normal[2, l, fa, fb])
        p = cons2prim(ale_get(u, i, j, a, b), equations)[4]
        tx = -p * nrm[1]
        ty = -p * nrm[2]
        if semi.viscous
            tx += sgn * sbnd[2, l, fa, fb]
            ty += sgn * sbnd[3, l, fa, fb]
        end
        xw = ale_get2(x, i, j, a, b)
        Fx += w[l] * tx
        Fy += w[l] * ty
        Mz += w[l] * ((xw[1] - pivot[1]) * ty - (xw[2] - pivot[2]) * tx)
    end
    return Fx, Fy, Mz
end

# Callbacks ----------------------------------------------------------------------------------

"""
    StepsizeCallbackALE(; cfl)

Sets the time step of [`SemidiscretizationALE`](@ref) runs before every step from
[`ale_max_dt`](@ref), after evaluating the ECAV coefficients of the current state.
"""
struct StepsizeCallbackALE
    cfl::Float64
end
StepsizeCallbackALE(; cfl) = DiscreteCallback((u, t, integrator) -> true,
                                              StepsizeCallbackALE(cfl);
                                              initialize = initialize_stepsize_ale!,
                                              save_positions = (false, false))

function (cb::StepsizeCallbackALE)(integrator)
    semi = integrator.p
    u = integrator.u
    t = integrator.t
    du = get_tmp_cache(integrator)[1]
    # the ECAV coefficients do not depend on `record`, which only adds the entropy budget
    rhs_ale!(du, u, semi, t; record = false)
    dt = ale_max_dt(semi, u, t, cb.cfl)
    set_proposed_dt!(integrator, dt)
    integrator.opts.dtmax = dt
    integrator.dtcache = dt
    derivative_discontinuity!(integrator, false)
    return nothing
end

function initialize_stepsize_ale!(cb, u, t, integrator)
    cb.affect!(integrator)
    return nothing
end

"""
    AnalysisCallbackALE(; interval = 100, exact_solution = nothing, io = stdout)

Every `interval` steps (and at the end), records `t`, the total entropy, `dS/dt`, the
semi-discrete entropy-budget residual, `max ε`, the fraction of cells with `ε > 0`, the smallest
cell margin `δ_k + ε_k D_k` and, if `exact_solution` is given, the L2 error of the density.
The history is available as `callback.affect!.history`.
"""
mutable struct AnalysisCallbackALE{ES, IO_}
    interval::Int
    exact_solution::ES
    io::IO_
    history::Vector{NamedTuple}
end

function AnalysisCallbackALE(; interval = 100, exact_solution = nothing, io = stdout)
    analysis = AnalysisCallbackALE(interval, exact_solution, io, NamedTuple[])
    condition = (u, t, integrator) -> integrator.stats.naccept % interval == 0 ||
                                      isfinished(integrator)
    return DiscreteCallback(condition, analysis; save_positions = (false, false),
                            initialize = (cb, u, t, integrator) -> cb.affect!(integrator))
end

function (cb::AnalysisCallbackALE)(integrator)
    semi = integrator.p
    u = integrator.u
    t = integrator.t
    d = ale_diagnostics(semi, u, t)
    l2 = cb.exact_solution === nothing ? NaN :
         ale_l2_error(semi, u, t, cb.exact_solution)
    entry = (; t, step = integrator.stats.naccept, S = d[:S], dSdt = d[:dSdt],
             budget_residual = d[:budget_residual], max_eps = d[:max_eps],
             active_fraction = d[:active_fraction], min_margin = d[:min_margin], l2_rho = l2)
    push!(cb.history, entry)
    if cb.io !== nothing
        @printf(cb.io,
            "ALE step %7d  t = %.5f  S = %.10e  dS/dt = %+.3e  budget res = %.1e  max eps = %.2e  active = %4.2f  min margin = %+.1e%s\n",
            entry.step, t, entry.S, entry.dSdt, entry.budget_residual, entry.max_eps,
            entry.active_fraction, entry.min_margin,
            isnan(l2) ? "" : @sprintf("  L2(rho) = %.4e", l2))
    end
    derivative_discontinuity!(integrator, false)
    return nothing
end

"""
    SaveSolutionCallbackALE(; dt, output_directory = "out", prefix = "ale_solution")

Writes the node coordinates `x`, the conservative variables `u`, the GCL-advanced Jacobian `J`
and the ECAV coefficients `eps` to `output_directory/prefix_NNNNNN.h5` at the start of the run and
then whenever the simulation time passes a multiple of `dt` (pass the save times as `tstops` to
`solve` to write at exactly those times). Arrays use the layout `u[variable, i, j, a, b]`
(node `(i, j)` of element `(a, b)`).
"""
mutable struct SaveSolutionCallbackALE
    dt::Float64
    output_directory::String
    prefix::String
    next_time::Float64
    count::Int
end

function SaveSolutionCallbackALE(; dt, output_directory = "out", prefix = "ale_solution")
    save = SaveSolutionCallbackALE(dt, output_directory, prefix, -Inf, 0)
    condition = (u, t, integrator) -> t >= save.next_time - 1e-12 * max(1, abs(t)) ||
                                      isfinished(integrator)
    return DiscreteCallback(condition, save; save_positions = (false, false),
                            initialize = (cb, u, t, integrator) -> begin
                                cb.affect!.next_time = t
                                cb.affect!(integrator)
                            end)
end

function (cb::SaveSolutionCallbackALE)(integrator)
    semi = integrator.p
    t = integrator.t
    u_ode = integrator.u
    du = get_tmp_cache(integrator)[1]
    rhs_ale!(du, u_ode, semi, t; record = true)      # current ECAV coefficients
    mkpath(cb.output_directory)
    filename = joinpath(cb.output_directory, @sprintf("%s_%06d.h5", cb.prefix, cb.count))
    q = ale_to_host(wrap_array_ale(u_ode, semi))
    nv = nvariables(semi.equations)
    h5open(filename, "w") do file
        attributes(file)["time"] = t
        attributes(file)["polydeg"] = semi.mesh.polydeg
        file["x"] = ale_to_host(semi.cache.x)
        file["u"] = ale_conservative_variables(semi, u_ode)
        file["J"] = q[nv + 1, :, :, :, :]
        file["eps"] = ale_to_host(semi.cache.eps)
    end
    cb.count += 1
    while cb.next_time <= t + 1e-12 * max(1, abs(t))
        cb.next_time += cb.dt
    end
    derivative_discontinuity!(integrator, false)
    return nothing
end
end # @muladd
