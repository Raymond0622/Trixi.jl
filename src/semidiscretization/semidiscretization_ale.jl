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
  reference position is `X`.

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
evaluation, so it may use non-constant global parameters without slowing down the node loops.
"""
struct ALEBlendedRigidMotion{Kinematics}
    kinematics::Kinematics
    pivot::SVector{2, Float64}
    r1::Float64
    r2::Float64
end
function ALEBlendedRigidMotion(kinematics; pivot, r1, r2)
    return ALEBlendedRigidMotion(kinematics, SVector{2, Float64}(pivot[1], pivot[2]),
                                 Float64(r1), Float64(r2))
end

# Motions are evaluated in two steps: `ale_motion_parameters(motion, t)` once per evaluation
# (default: just `t`), then `ale_motion_node(motion, X, params)` at every node (default:
# `motion(X, t)`). Plain functions `motion(X, t)` work; they should only use constants or
# captured local variables to stay type-stable.
@inline ale_motion_parameters(motion, t) = t
@inline ale_motion_node(motion, X, t) = motion(X, t)

function ale_motion_parameters(motion::ALEBlendedRigidMotion, t)
    h, hd, th, thd = motion.kinematics(t)
    return (Float64(h), Float64(hd), Float64(th), Float64(thd))
end

@inline function ale_motion_node(motion::ALEBlendedRigidMotion, X, params)
    h, hd, th, thd = params
    (; pivot, r1, r2) = motion
    z = clamp((hypot(X[1] - pivot[1], X[2] - pivot[2]) - r1) / (r2 - r1), 0.0, 1.0)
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
                          ecav = true, mu = nothing, prandtl = 0.72)

Moving-mesh (ALE) weak-form LGL DGSEM with the local Lax-Friedrichs flux and the
entropy-correction artificial viscosity (ECAV) extended to moving meshes. The state vector holds
`(Ju, J)` at every node; `J` is advanced with the discrete GCL by the time integrator.

`boundary_conditions` is a `NamedTuple` with entries `x_neg`, `x_pos`, `y_neg`, `y_pos` for the
non-periodic directions. Passing a viscosity `mu` adds the compressible Navier-Stokes terms.

See `examples/ale_2d_dgsem/` and the module notes at the top of this file.
"""
struct SemidiscretizationALE{Mesh, Equations, Basis, InitialCondition, BoundaryConditions,
                             Cache}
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
end

function SemidiscretizationALE(mesh::ALEMesh2D, equations::CompressibleEulerEquations2D,
                               initial_condition; boundary_conditions = (;),
                               ecav = true, mu = nothing, prandtl = 0.72)
    Kx, Ky = mesh.cells_per_dimension
    for (dir, per) in enumerate(mesh.periodicity)
        names = dir == 1 ? (:x_neg, :x_pos) : (:y_neg, :y_pos)
        for name in names
            if !per && !haskey(boundary_conditions, name)
                throw(ArgumentError("direction $dir is not periodic: boundary condition `$name` required"))
            end
        end
    end
    basis = LobattoLegendreBasis(mesh.polydeg)
    cache = create_cache_ale(mesh, basis)
    viscous = mu !== nothing
    return SemidiscretizationALE(mesh, equations, basis, initial_condition,
                                 boundary_conditions, ecav, viscous,
                                 viscous ? Float64(mu) : 0.0, Float64(prandtl), cache)
end

function Base.show(io::IO, semi::SemidiscretizationALE)
    print(io, "SemidiscretizationALE(", semi.mesh, ", ", semi.equations, ", ecav = ",
          semi.ecav, ", viscous = ", semi.viscous, ")")
end

nvariables_ale(semi::SemidiscretizationALE) = nvariables(semi.equations) + 1

function create_cache_ale(mesh::ALEMesh2D, basis)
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

    nv = 4
    node_vec(m) = Array{Float64}(undef, m, n, n, Kx, Ky)
    elem() = zeros(Float64, Kx, Ky)
    cache = (; nodes, weights, D, Dhat, X,
             x = node_vec(2), xdot = node_vec(2), Ja1 = node_vec(2), Ja2 = node_vec(2),
             Jdot = Array{Float64}(undef, n, n, Kx, Ky),
             u = node_vec(nv), v = node_vec(nv), g1 = node_vec(nv), g2 = node_vec(nv),
             R = node_vec(nv), Jth1 = node_vec(nv), Jth2 = node_vec(nv),
             Jns1 = node_vec(nv), Jns2 = node_vec(nv),
             st1 = node_vec(nv), st2 = node_vec(nv), ste1 = node_vec(nv),
             ste2 = node_vec(nv), visc = node_vec(nv),
             # faces: direction 1 has (Kx + 1) x Ky faces, direction 2 Kx x (Ky + 1)
             gstar = (Array{Float64}(undef, nv, n, Kx + 1, Ky),
                      Array{Float64}(undef, nv, n, Kx, Ky + 1)),
             vstar = (Array{Float64}(undef, nv, n, Kx + 1, Ky),
                      Array{Float64}(undef, nv, n, Kx, Ky + 1)),
             normal = (Array{Float64}(undef, 2, n, Kx + 1, Ky),
                       Array{Float64}(undef, 2, n, Kx, Ky + 1)),
             phi_minus = (zeros(n, Kx + 1, Ky), zeros(n, Kx, Ky + 1)),  # Φ seen from the - element
             phi_plus = (zeros(n, Kx + 1, Ky), zeros(n, Kx, Ky + 1)),   # Φ seen from the + element
             abs_minus = (zeros(n, Kx + 1, Ky), zeros(n, Kx, Ky + 1)),
             abs_plus = (zeros(n, Kx + 1, Ky), zeros(n, Kx, Ky + 1)),
             face_production = (zeros(n, Kx + 1, Ky), zeros(n, Kx, Ky + 1)),
             vwall = (Array{Float64}(undef, nv, n, Kx + 1, Ky),
                      Array{Float64}(undef, nv, n, Kx, Ky + 1)),
             sbnd = (zeros(nv, n, Kx + 1, Ky), zeros(nv, n, Kx, Ky + 1)),
             delta = elem(), scale = elem(), dissipation = elem(), eps = elem(),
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

"""
    compute_coefficients(t, semi::SemidiscretizationALE)

State vector `(Ju, J)` of the initial condition at time `t`, with `J` from the mesh geometry.
"""
function compute_coefficients(t, semi::SemidiscretizationALE)
    (; mesh, equations, cache) = semi
    update_geometry_ale!(cache, mesh, t)
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    u = zeros(Float64, nv + 1, n, n, Kx, Ky)
    for b in 1:Ky, a in 1:Kx, j in 1:n, i in 1:n
        Jg = jacobian_geometric_ale(cache, i, j, a, b)
        x = SVector(cache.x[1, i, j, a, b], cache.x[2, i, j, a, b])
        u0 = semi.initial_condition(x, t, equations)
        for c in 1:nv
            u[c, i, j, a, b] = Jg * u0[c]
        end
        u[nv + 1, i, j, a, b] = Jg
    end
    return vec(u)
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

@inline function jacobian_geometric_ale(cache, i, j, a, b)
    (; D, x) = cache
    n = size(D, 1)
    xr = xs = yr = ys = 0.0
    for k in 1:n
        xr += D[i, k] * x[1, k, j, a, b]
        yr += D[i, k] * x[2, k, j, a, b]
        xs += D[j, k] * x[1, i, k, a, b]
        ys += D[j, k] * x[2, i, k, a, b]
    end
    return xr * ys - xs * yr
end

# node positions, velocities, metric terms Ja¹, Ja² and the GCL rate at time t
function update_geometry_ale!(cache, mesh::ALEMesh2D, t)
    params = ale_motion_parameters(mesh.motion, t)
    update_geometry_ale!(cache, mesh, mesh.motion, params)
    return nothing
end

function update_geometry_ale!(cache, mesh::ALEMesh2D, motion, params)
    (; X, x, xdot, Ja1, Ja2, Jdot, D) = cache
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        @inbounds for j in 1:n, i in 1:n
            xn, xd = ale_motion_node(motion, SVector(X[1, i, j, a, b], X[2, i, j, a, b]),
                                     params)
            x[1, i, j, a, b] = xn[1]
            x[2, i, j, a, b] = xn[2]
            xdot[1, i, j, a, b] = xd[1]
            xdot[2, i, j, a, b] = xd[2]
        end
        @inbounds for j in 1:n, i in 1:n
            xr = xs = yr = ys = 0.0
            for k in 1:n
                xr += D[i, k] * x[1, k, j, a, b]
                yr += D[i, k] * x[2, k, j, a, b]
                xs += D[j, k] * x[1, i, k, a, b]
                ys += D[j, k] * x[2, i, k, a, b]
            end
            Ja1[1, i, j, a, b] = ys
            Ja1[2, i, j, a, b] = -xs
            Ja2[1, i, j, a, b] = -yr
            Ja2[2, i, j, a, b] = xr
        end
        @inbounds for j in 1:n, i in 1:n
            s = 0.0
            for k in 1:n
                s += D[i, k] * (Ja1[1, k, j, a, b] * xdot[1, k, j, a, b] +
                      Ja1[2, k, j, a, b] * xdot[2, k, j, a, b])
                s += D[j, k] * (Ja2[1, i, k, a, b] * xdot[1, i, k, a, b] +
                      Ja2[2, i, k, a, b] * xdot[2, i, k, a, b])
            end
            Jdot[i, j, a, b] = s
        end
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

# Right-hand side ---------------------------------------------------------------------------

"""
    rhs_ale!(du_ode, u_ode, semi::SemidiscretizationALE, t; record = false)

Moving-mesh right-hand side for `(Ju, J)`. With `record = true` the cell entropy residuals, ECAV
coefficients and the terms of the semi-discrete entropy budget are stored in
`semi.cache.diagnostics`.
"""
function rhs_ale!(du_ode, u_ode, semi::SemidiscretizationALE, t; record = false)
    (; mesh, equations, cache) = semi
    (; weights, D, Dhat, x, xdot, Ja1, Ja2, Jdot, u, v, g1, g2, R) = cache
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    q = wrap_array_ale(u_ode, semi)
    dq = wrap_array_ale(du_ode, semi)
    w = weights

    update_geometry_ale!(cache, mesh, t)

    # ---- nodal states, entropy variables and contravariant ALE fluxes; weak-form volume term
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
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
            r = zero(SVector{4, Float64})
            for k in 1:n
                r = r + Dhat[i, k] * ale_get(g1, k, j, a, b) +
                    Dhat[j, k] * ale_get(g2, i, k, a, b)
            end
            ale_set!(R, r, i, j, a, b)
        end
    end

    # ---- surface fluxes (LLF in ALE form), face entropy fluxes Φ, face production
    for dir in 1:2
        surface_fluxes_ale!(cache, semi, dir, t)
    end

    # ---- cell entropy residual δ_k and its round-off scale
    (; delta, scale) = cache
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        d = 0.0
        s = 0.0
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
        for dir in 1:2
            K, idx = dir == 1 ? (Kx, a) : (Ky, b)
            per = mesh.periodicity[dir]
            fm = idx
            fp = ale_plus_face(idx, K, per)
            for l in 1:n
                if dir == 1
                    d += w[l] * cache.phi_plus[1][l, fm, b] -
                         w[l] * cache.phi_minus[1][l, fp, b]
                    s += w[l] * (cache.abs_plus[1][l, fm, b] + cache.abs_minus[1][l, fp, b])
                else
                    d += w[l] * cache.phi_plus[2][l, a, fm] -
                         w[l] * cache.phi_minus[2][l, a, fp]
                    s += w[l] * (cache.abs_plus[2][l, a, fm] + cache.abs_minus[2][l, a, fp])
                end
            end
        end
        delta[a, b] = d
        scale[a, b] = s
    end

    need_gradient = semi.ecav || semi.viscous || record
    if need_gradient
        viscous_terms_ale!(cache, semi, q, t, record)
    else
        fill!(cache.visc, 0)
        fill!(cache.eps, 0)
    end

    # ---- assemble
    (; visc) = cache
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        @inbounds for j in 1:n, i in 1:n
            for c in 1:nv
                dq[c, i, j, a, b] = R[c, i, j, a, b] + visc[c, i, j, a, b]
            end
            dq[nv + 1, i, j, a, b] = Jdot[i, j, a, b]
        end
    end

    if record
        record_budget_ale!(cache, semi, q, dq)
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

function surface_fluxes_ale!(cache, semi, dir, t)
    bcm, bcp = ale_direction_bcs(semi, dir)
    surface_fluxes_ale_kernel!(cache, semi, dir, t, bcm, bcp)
    return nothing
end

function surface_fluxes_ale_kernel!(cache, semi, dir, t, bcm, bcp)
    (; mesh, equations, boundary_conditions) = semi
    (; weights, x, xdot, Ja1, Ja2, u, v, R) = cache
    w = weights
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    per = mesh.periodicity[dir]
    K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
    Ja = dir == 1 ? Ja1 : Ja2
    gstar = cache.gstar[dir]
    vstar = cache.vstar[dir]
    normal = cache.normal[dir]
    phi_minus, phi_plus = cache.phi_minus[dir], cache.phi_plus[dir]
    abs_minus, abs_plus = cache.abs_minus[dir], cache.abs_plus[dir]
    fprod = cache.face_production[dir]
    nf = ale_nfaces(K, per)

    Threads.@threads :static for o in 1:Ko
        @inbounds for f in 1:nf, l in 1:n
            em = ale_minus_element(f, K, per)
            ep = ale_plus_element(f, K, per)
            # (a, b) and trace node (i, j) of the - and + elements
            if em > 0
                am, bm = dir == 1 ? (em, o) : (o, em)
                im, jm = ale_trace_index(dir, 2, l, n)
            end
            if ep > 0
                ap, bp = dir == 1 ? (ep, o) : (o, ep)
                ip, jp = ale_trace_index(dir, 1, l, n)
            end
            fa, fb = dir == 1 ? (f, o) : (o, f)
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
                bc = bcm
                uR = ale_get(u, ip, jp, ap, bp)
                ghost = ale_boundary_ghost(bc, uR, xf, nrm, xd, t, equations)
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
                bc = bcp
                uL = ale_get(u, im, jm, am, bm)
                ghost = ale_boundary_ghost(bc, uL, xf, nrm, xd, t, equations)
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
    end
    return nothing
end

# BR1 gradient of v, ECAV coefficient, ECAV (+ Navier-Stokes) viscous term
function viscous_terms_ale!(cache, semi, q, t, record)
    (; mesh, equations, boundary_conditions) = semi
    (; weights, D, xdot, Ja1, Ja2, u, v, Jth1, Jth2, Jns1, Jns2, st1, st2, ste1, ste2,
    visc, delta, scale, dissipation, eps) = cache
    w = weights
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    viscous = semi.viscous
    mu = semi.mu
    kappa = mu * equations.gamma * equations.inv_gamma_minus_one / semi.prandtl

    # ---- J θ = Σ_i Jaⁱ D_i v (strong derivative), then lift (v* - v) n at interior faces
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        @inbounds for j in 1:n, i in 1:n
            dvr = zero(SVector{4, Float64})
            dvs = zero(SVector{4, Float64})
            for k in 1:n
                dvr = dvr + D[i, k] * ale_get(v, k, j, a, b)
                dvs = dvs + D[j, k] * ale_get(v, i, k, a, b)
            end
            ale_set!(Jth1, Ja1[1, i, j, a, b] * dvr + Ja2[1, i, j, a, b] * dvs, i, j, a, b)
            ale_set!(Jth2, Ja1[2, i, j, a, b] * dvr + Ja2[2, i, j, a, b] * dvs, i, j, a, b)
        end
    end
    for dir in 1:2
        lift_gradient_ale!(cache, semi, dir)
    end
    # Navier-Stokes gradient: the same, plus the lifting to the no-slip state at no-slip walls
    if viscous
        copyto!(Jns1, Jth1)
        copyto!(Jns2, Jth2)
        for dir in 1:2
            lift_noslip_gradient_ale!(cache, semi, dir)
        end
    end

    # ---- dissipation D_k, ECAV coefficient, nodal viscous fluxes (contravariant)
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        dk = 0.0
        @inbounds for j in 1:n, i in 1:n
            J = q[nv + 1, i, j, a, b]
            un = ale_get(u, i, j, a, b)
            K = dudv_ale(un, equations)
            th1 = ale_get(Jth1, i, j, a, b) / J
            th2 = ale_get(Jth2, i, j, a, b) / J
            dk += w[i] * w[j] * J * (dot(th1, K * th1) + dot(th2, K * th2))
        end
        dissipation[a, b] = dk
        need = -delta[a, b] > 1e-13 * scale[a, b] ? -delta[a, b] : 0.0
        epsk = dk > 1e-300 ? need / dk : 0.0
        eps[a, b] = semi.ecav ? epsk : 0.0
        @inbounds for j in 1:n, i in 1:n
            J = q[nv + 1, i, j, a, b]
            un = ale_get(u, i, j, a, b)
            K = dudv_ale(un, equations)
            sx = eps[a, b] * (K * (ale_get(Jth1, i, j, a, b) / J))
            sy = eps[a, b] * (K * (ale_get(Jth2, i, j, a, b) / J))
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
    end

    # ---- divergence of the viscous flux (strong form) plus lifting of (σ* - σ)⋅n
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        @inbounds for j in 1:n, i in 1:n
            r = zero(SVector{4, Float64})
            for k in 1:n
                r = r + D[i, k] * ale_get(st1, k, j, a, b) + D[j, k] * ale_get(st2, i, k, a, b)
            end
            ale_set!(visc, r, i, j, a, b)
        end
    end
    for dir in 1:2
        lift_viscous_flux_ale!(cache, semi, dir)
    end
    return nothing
end

function lift_gradient_ale!(cache, semi, dir)
    (; mesh) = semi
    (; weights, v, Jth1, Jth2) = cache
    w = weights
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    per = mesh.periodicity[dir]
    K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
    vstar, normal = cache.vstar[dir], cache.normal[dir]
    nf = ale_nfaces(K, per)
    Threads.@threads :static for o in 1:Ko
        @inbounds for f in 1:nf, l in 1:n
            em = ale_minus_element(f, K, per)
            ep = ale_plus_element(f, K, per)
            (em > 0 && ep > 0) || continue          # v* = v at domain boundaries
            fa, fb = dir == 1 ? (f, o) : (o, f)
            am, bm = dir == 1 ? (em, o) : (o, em)
            ap, bp = dir == 1 ? (ep, o) : (o, ep)
            im, jm = ale_trace_index(dir, 2, l, n)
            ip, jp = ale_trace_index(dir, 1, l, n)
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
    end
    return nothing
end

function lift_noslip_gradient_ale!(cache, semi, dir)
    (; mesh, equations, boundary_conditions) = semi
    (; weights, v, u, xdot, Jns1, Jns2) = cache
    w = weights
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    per = mesh.periodicity[dir]
    per && return nothing
    K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
    normal, vwall = cache.normal[dir], cache.vwall[dir]
    for side in 1:2
        bc = boundary_conditions[ale_boundary_name(dir, side)]
        bc isa BoundaryConditionALENoSlipWall || continue
        f = side == 1 ? 1 : K + 1
        e = side == 1 ? 1 : K
        for o in 1:Ko, l in 1:n
            a, b = dir == 1 ? (e, o) : (o, e)
            i, j = ale_trace_index(dir, side, l, n)
            fa, fb = dir == 1 ? (f, o) : (o, f)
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
    end
    return nothing
end

function lift_viscous_flux_ale!(cache, semi, dir)
    bcm, bcp = ale_direction_bcs(semi, dir)
    lift_viscous_flux_ale_kernel!(cache, semi, dir, bcm, bcp)
    return nothing
end

function lift_viscous_flux_ale_kernel!(cache, semi, dir, bcm, bcp)
    (; mesh, boundary_conditions) = semi
    (; weights, xdot, st1, st2, ste1, ste2, visc) = cache
    w = weights
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    per = mesh.periodicity[dir]
    K, Ko = dir == 1 ? (Kx, Ky) : (Ky, Kx)
    st, ste = dir == 1 ? (st1, ste1) : (st2, ste2)
    sbnd = cache.sbnd[dir]
    nf = ale_nfaces(K, per)
    Threads.@threads :static for o in 1:Ko
        @inbounds for f in 1:nf, l in 1:n
            em = ale_minus_element(f, K, per)
            ep = ale_plus_element(f, K, per)
            fa, fb = dir == 1 ? (f, o) : (o, f)
            if em > 0 && ep > 0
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
                bc = side == 1 ? bcm : bcp
                # Navier-Stokes flux from the interior, no ECAV flux
                sb = ale_get(st, i, j, a, b) - ale_get(ste, i, j, a, b)
                if bc isa BoundaryConditionALENoSlipWall    # adiabatic: energy flux = wall work
                    xd = ale_get2(xdot, i, j, a, b)
                    sb = SVector(sb[1], sb[2], sb[3], xd[1] * sb[2] + xd[2] * sb[3])
                end
                for c in 1:4
                    sbnd[c, l, fa, fb] = sb[c]
                    if side == 1
                        visc[c, i, j, a, b] -= (sb[c] - st[c, i, j, a, b]) / w[1]
                    else
                        visc[c, i, j, a, b] += (sb[c] - st[c, i, j, a, b]) / w[n]
                    end
                end
            end
        end
    end
    return nothing
end

# Semi-discrete entropy budget: dS/dt + B - T = -Σ(δ + εD) + Σ π_f - NS dissipation
function record_budget_ale!(cache, semi, q, dq)
    (; mesh, equations, boundary_conditions) = semi
    (; weights, u, v, Jdot, delta, eps, dissipation, Jns1, Jns2, st1, st2, ste1, ste2) = cache
    w = weights
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    diag = cache.diagnostics

    mu = semi.mu
    kappa = mu * equations.gamma * equations.inv_gamma_minus_one / semi.prandtl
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
ECAV coefficients of the last `record = true` evaluation.
"""
function ale_max_dt(semi::SemidiscretizationALE, u_ode, t, cfl)
    (; mesh, equations, cache) = semi
    (; nodes, Ja1, Ja2, xdot, eps) = cache
    q = wrap_array_ale(u_ode, semi)
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    dr = minimum(diff(nodes))
    lam_k = zeros(Kx, Ky)
    dtd_k = fill(Inf, Kx, Ky)
    Threads.@threads :static for e in 1:(Kx * Ky)
        a = (e - 1) % Kx + 1
        b = (e - 1) ÷ Kx + 1
        hk = Inf
        rho_min = Inf
        lam_max = 0.0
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
        lam_k[a, b] = lam_max
        nu = semi.viscous ?
             (semi.mu / rho_min) * max(4 / 3, equations.gamma / semi.prandtl) : 0.0
        diff_k = eps[a, b] + nu
        if diff_k > 0
            dtd_k[a, b] = 0.2 * hk^2 / diff_k
        end
    end
    lam_max = maximum(lam_k)
    dt_diff = minimum(dtd_k)
    return min(cfl * dr / lam_max, dt_diff)
end

"""
    ale_node_coordinates(semi::SemidiscretizationALE, t)

Node coordinates `x[1:2, i, j, a, b]` at time `t`.
"""
function ale_node_coordinates(semi::SemidiscretizationALE, t)
    update_geometry_ale!(semi.cache, semi.mesh, t)
    return copy(semi.cache.x)
end

"""
    ale_conservative_variables(semi::SemidiscretizationALE, u_ode)

Conservative variables `u = (Ju)/J` at the nodes, as an array `u[1:4, i, j, a, b]`.
"""
function ale_conservative_variables(semi::SemidiscretizationALE, u_ode)
    q = wrap_array_ale(u_ode, semi)
    nv = nvariables(semi.equations)
    return q[1:nv, :, :, :, :] ./ q[nv + 1:nv + 1, :, :, :, :]
end

"""
    ale_l2_error(semi::SemidiscretizationALE, u_ode, t, exact; variable = 1)

Discrete L2 error `sqrt(Σ w J (u - u_exact)²)` of one conservative variable, with `J` the
GCL-advanced Jacobian.
"""
function ale_l2_error(semi::SemidiscretizationALE, u_ode, t, exact; variable = 1)
    (; mesh, equations, cache) = semi
    update_geometry_ale!(cache, mesh, t)
    q = wrap_array_ale(u_ode, semi)
    Kx, Ky = mesh.cells_per_dimension
    n = mesh.polydeg + 1
    nv = nvariables(equations)
    w = cache.weights
    err = 0.0
    for b in 1:Ky, a in 1:Kx, j in 1:n, i in 1:n
        J = q[nv + 1, i, j, a, b]
        ue = exact(ale_get2(cache.x, i, j, a, b), t, equations)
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
    w = cache.weights
    Fx = Fy = Mz = 0.0
    for o in 1:Ko, l in 1:n
        fa, fb = dir == 1 ? (f, o) : (o, f)
        a, b = dir == 1 ? (e, o) : (o, e)
        i, j = ale_trace_index(dir, side, l, n)
        nrm = sgn * SVector(cache.normal[dir][1, l, fa, fb], cache.normal[dir][2, l, fa, fb])
        p = cons2prim(ale_get(cache.u, i, j, a, b), equations)[4]
        tx = -p * nrm[1]
        ty = -p * nrm[2]
        if semi.viscous
            tx += sgn * cache.sbnd[dir][2, l, fa, fb]
            ty += sgn * cache.sbnd[dir][3, l, fa, fb]
        end
        xw = ale_get2(cache.x, i, j, a, b)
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
    rhs_ale!(du, u, semi, t; record = true)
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
    q = wrap_array_ale(u_ode, semi)
    nv = nvariables(semi.equations)
    h5open(filename, "w") do file
        attributes(file)["time"] = t
        attributes(file)["polydeg"] = semi.mesh.polydeg
        file["x"] = semi.cache.x
        file["u"] = ale_conservative_variables(semi, u_ode)
        file["J"] = q[nv + 1, :, :, :, :]
        file["eps"] = semi.cache.eps
    end
    cb.count += 1
    while cb.next_time <= t + 1e-12 * max(1, abs(t))
        cb.next_time += cb.dt
    end
    derivative_discontinuity!(integrator, false)
    return nothing
end
end # @muladd
