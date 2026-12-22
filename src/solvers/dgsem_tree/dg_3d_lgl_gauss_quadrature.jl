# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# LGL storage with Gauss-quadrature weak forms on a conforming `TreeMesh{3}`
# (3D version of the `TreeMesh{2}` implementation in `dg_2d.jl`, `dg_2d_parabolic.jl`
# and `dg_2d_artificial_viscosity.jl`):
#
#   DGSEM(LobattoLegendreBasis(N),
#         SurfaceIntegralWeakFormGauss(surface_flux; entropy_projection = true),
#         VolumeIntegralWeakFormGauss(; entropy_projection = true),
#         MortarEntropy(basis; nodes = :gauss))
#
# - Volume: u_G = u((I ⊗ I ⊗ I) v(u_L)) at the tensor Gauss points, lifted with
#   `Qhat ⊗ R ⊗ R`, `R ⊗ Qhat ⊗ R`, `R ⊗ R ⊗ Qhat` onto the LGL nodes.
# - Faces: traces u(I ⊗ I v(u_face)) at the n × n Gauss face nodes, Riemann flux there,
#   lifted with `L ⊗ L` (`L = I^T W_G`) and the lumped LGL mass.
# - Parabolic gradient and divergence: the same Gauss quadrature (linear interpolation
#   of the gradient variables / parabolic fluxes), so the SBP pairing used by ECAV holds.
# - ECAV residual: LGL volume term plus the Gauss-face ψ·n with the projected traces.
#
# Only conforming meshes without physical boundaries (periodic) are supported.

# Parabolic part at the Gauss points: see `LGL_GAUSS_PARABOLIC_AT_GAUSS` in
# lgl_gauss_parabolic_at_gauss.jl.

function create_cache_volume_integral(mesh::TreeMesh{3}, equations,
                                      volume_integral::VolumeIntegralWeakFormGauss,
                                      dg::DG, cache_containers, uEltype)
    if !(dg.basis isa LobattoLegendreBasis &&
         dg.surface_integral isa SurfaceIntegralWeakFormGauss &&
         mortar_uses_gauss_nodes(dg))
        throw(ArgumentError("`VolumeIntegralWeakFormGauss` on a `TreeMesh{3}` requires a " *
                            "`LobattoLegendreBasis`, `SurfaceIntegralWeakFormGauss` and " *
                            "`MortarEntropy(basis; nodes = :gauss)`"))
    end
    n = nnodes(dg)
    nvars = nvariables(equations)
    I_lg, Qhat, R = gauss_volume_quadrature_operators(dg.basis)
    A4d = Array{uEltype, 4}
    A3d = Array{uEltype, 3}
    volume_buffer() = [A4d(undef, nvars, n, n, n) for _ in 1:Threads.maxthreadid()]
    face_buffer() = [A3d(undef, nvars, n, n) for _ in 1:Threads.maxthreadid()]
    gauss_volume_entropy_projection = Val(uses_entropy_projection(volume_integral))
    gauss_parabolic = gauss_parabolic_cache_or_nothing(mesh, equations, dg, uEltype)
    return (; gauss_parabolic, gauss_volume_interp = I_lg, gauss_volume_Qhat = Qhat,
            gauss_volume_R = R,
            gauss_face_lift = gauss_face_lift_from_gauss_nodes(dg.basis),
            gauss_face_weights = last(gauss_nodes_weights(n, real(dg.basis))),
            gauss_volume_u_threaded = volume_buffer(),
            gauss_volume_f_threaded = volume_buffer(),
            gauss_volume_tmp_threaded = volume_buffer(),
            gauss_volume_tmp2_threaded = volume_buffer(),
            gauss_volume_out_threaded = volume_buffer(),
            gauss_face_in_threaded = face_buffer(),
            gauss_face_out_threaded = face_buffer(),
            gauss_face_tmp_threaded = face_buffer(),
            gauss_volume_entropy_projection)
end

# buf_out[v, a, b] = Σ_{i, j} A[a, i] A[b, j] buf_in[v, i, j] (buf_in, out: nvars × n × n)
@inline function tensor_face_apply!(buf_out, A, buf_in, tmp)
    nv = size(buf_in, 1)
    n = size(A, 2)
    for b in axes(buf_in, 3), a in axes(A, 1), v in 1:nv
        acc = zero(eltype(tmp))
        for i in 1:n
            acc = acc + A[a, i] * buf_in[v, i, b]
        end
        tmp[v, a, b] = acc
    end
    for b in axes(A, 1), a in axes(A, 1), v in 1:nv
        acc = zero(eltype(buf_out))
        for j in 1:n
            acc = acc + A[b, j] * tmp[v, a, j]
        end
        buf_out[v, a, b] = acc
    end
    return nothing
end

@inline function get_face_buffer_vars(buffer, equations, a, b)
    return SVector(ntuple(@inline(v -> buffer[v, a, b]), Val(nvariables(equations))))
end

@inline function set_face_buffer_vars!(buffer, u_node, equations, a, b)
    for v in eachvariable(equations)
        buffer[v, a, b] = u_node[v]
    end
    return nothing
end

# LGL node of `element` on face `direction` (1: -x, 2: +x, 3: -y, 4: +y, 5: -z, 6: +z)
# with face indices `(a, b)` in the `TreeMesh{3}` face ordering.
@inline function lgl_face_node_indices_3d(direction, a, b, n)
    if direction == 1
        return (1, a, b)
    elseif direction == 2
        return (n, a, b)
    elseif direction == 3
        return (a, 1, b)
    elseif direction == 4
        return (a, n, b)
    elseif direction == 5
        return (a, b, 1)
    else
        return (a, b, n)
    end
end

# Gauss face trace of `element` on face `direction` into `out` (nvars × n × n):
#   Val(true):  u((I ⊗ I) v(u_face))   (entropy projection)
#   Val(false): (I ⊗ I) u_face         (stored variables, e.g. parabolic)
@inline function gauss_face_trace_3d!(buf_out, buf_in, tmp, values, element, direction,
                                      I_lg, equations, dg, ::Val{true})
    n = nnodes(dg)
    for b in eachnode(dg), a in eachnode(dg)
        i, j, k = lgl_face_node_indices_3d(direction, a, b, n)
        u_node = get_node_vars(values, equations, dg, i, j, k, element)
        set_face_buffer_vars!(buf_in, cons2entropy(u_node, equations), equations, a, b)
    end
    tensor_face_apply!(buf_out, I_lg, buf_in, tmp)
    for b in eachnode(dg), a in eachnode(dg)
        w_node = get_face_buffer_vars(buf_out, equations, a, b)
        set_face_buffer_vars!(buf_out, entropy2cons(w_node, equations), equations, a, b)
    end
    return nothing
end

@inline function gauss_face_trace_3d!(buf_out, buf_in, tmp, values, element, direction,
                                      I_lg, equations, dg, ::Val{false})
    n = nnodes(dg)
    for b in eachnode(dg), a in eachnode(dg)
        i, j, k = lgl_face_node_indices_3d(direction, a, b, n)
        for v in eachvariable(equations)
            buf_in[v, a, b] = values[v, i, j, k, element]
        end
    end
    tensor_face_apply!(buf_out, I_lg, buf_in, tmp)
    return nothing
end

@inline function gauss_trace_projection_3d(equations, dg)
    if equations isa AbstractEquationsParabolic
        return Val(false)
    else
        return Val(uses_entropy_projection(dg.surface_integral))
    end
end

function check_lgl_gauss_quadrature_mesh_3d(dg, cache)
    if !isempty(eachboundary(dg, cache)) || !isempty(eachmortar(dg, cache))
        throw(ArgumentError("LGL storage with Gauss quadrature on a `TreeMesh{3}` is only " *
                            "implemented for conforming periodic meshes"))
    end
    return nothing
end

###############################################################################
# Hyperbolic part

Base.@propagate_inbounds function weak_form_gauss_kernel!(du, u, element,
                                                          ::Type{<:TreeMesh{3}},
                                                          have_nonconservative_terms::False,
                                                          equations, dg::DGSEM, cache,
                                                          alpha = true)
    @unpack gauss_volume_interp, gauss_volume_Qhat, gauss_volume_R = cache
    tid = Threads.threadid()
    u_gauss = cache.gauss_volume_u_threaded[tid]
    f_gauss = cache.gauss_volume_f_threaded[tid]
    tmp1 = cache.gauss_volume_tmp_threaded[tid]
    tmp2 = cache.gauss_volume_tmp2_threaded[tid]
    contrib = cache.gauss_volume_out_threaded[tid]

    # Gauss volume states (f_gauss holds v(u_L) for the entropy projection)
    if cache.gauss_volume_entropy_projection isa Val{true}
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, k, element)
            set_node_vars!(f_gauss, cons2entropy(u_node, equations), equations, dg,
                           i, j, k)
        end
        multiply_dimensionwise!(u_gauss, gauss_volume_interp, f_gauss, tmp1, tmp2)
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            w_node = get_node_vars(u_gauss, equations, dg, i, j, k)
            set_node_vars!(u_gauss, entropy2cons(w_node, equations), equations, dg,
                           i, j, k)
        end
    else
        multiply_dimensionwise!(u_gauss, gauss_volume_interp,
                                view(u, :, :, :, :, element), tmp1, tmp2)
    end

    Q = gauss_volume_Qhat
    R = gauss_volume_R
    for (orientation, A1, A2, A3) in ((1, Q, R, R), (2, R, Q, R), (3, R, R, Q))
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u_gauss, equations, dg, i, j, k)
            set_node_vars!(f_gauss, flux(u_node, orientation, equations), equations, dg,
                           i, j, k)
        end
        multiply_dimensionwise!(contrib, A1, A2, A3, f_gauss, tmp1, tmp2)
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            for v in eachvariable(equations)
                du[v, i, j, k, element] = du[v, i, j, k, element] +
                                          alpha * contrib[v, i, j, k]
            end
        end
    end

    return nothing
end

# Hyperbolic traces (entropy projected) and, for the parabolic gradient, linearly
# interpolated gradient variables at the Gauss face nodes.
function prolong2interfaces!(backend::Nothing, cache, u, mesh::TreeMesh{3}, equations,
                             dg::DGSEMLGLGaussQuadrature)
    check_lgl_gauss_quadrature_mesh_3d(dg, cache)
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces
    interfaces_u = interfaces.u
    I_lg = cache.gauss_volume_interp
    projection = gauss_trace_projection_3d(equations, dg)

    @threaded for interface in eachinterface(dg, cache)
        tid = Threads.threadid()
        face_in = cache.gauss_face_in_threaded[tid]
        face_out = cache.gauss_face_out_threaded[tid]
        face_tmp = cache.gauss_face_tmp_threaded[tid]
        orientation = orientations[interface]
        for side in 1:2
            # left element: + face, right element: - face
            element = neighbor_ids[side, interface]
            direction = side == 1 ? 2 * orientation : 2 * orientation - 1
            gauss_face_trace_3d!(face_out, face_in, face_tmp, u, element, direction, I_lg, equations,
                                 dg, projection)
            for b in eachnode(dg), a in eachnode(dg), v in eachvariable(equations)
                interfaces_u[side, v, a, b, interface] = face_out[v, a, b]
            end
        end
    end

    return nothing
end

# Negative surface integral with the Gauss lift `L ⊗ L` (also used for the parabolic
# divergence). `f*` is stored at the Gauss face nodes.
function calc_surface_integral!(backend::Nothing, du, u, mesh::TreeMesh{3},
                                equations, surface_integral::SurfaceIntegralWeakFormGauss,
                                dg::DGSEM{<:LobattoLegendreBasis}, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements
    L = cache.gauss_face_lift
    n = nnodes(dg)
    factor = inverse_weights[1]

    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        face_in = cache.gauss_face_in_threaded[tid]
        face_out = cache.gauss_face_out_threaded[tid]
        face_tmp = cache.gauss_face_tmp_threaded[tid]
        for direction in 1:6
            for b in eachnode(dg), a in eachnode(dg), v in eachvariable(equations)
                face_in[v, a, b] = surface_flux_values[v, a, b, direction, element]
            end
            tensor_face_apply!(face_out, L, face_in, face_tmp)
            face_sign = iseven(direction) ? 1 : -1
            for b in eachnode(dg), a in eachnode(dg)
                scale = face_sign * factor * inverse_weights[a] * inverse_weights[b]
                i, j, k = lgl_face_node_indices_3d(direction, a, b, n)
                for v in eachvariable(equations)
                    du[v, i, j, k, element] = du[v, i, j, k, element] +
                                              scale * face_out[v, a, b]
                end
            end
        end
    end

    return nothing
end

###############################################################################
# Parabolic part

# buf_out[:, :, :, :, element] += (A1 ⊗ A2 ⊗ A3) (I ⊗ I ⊗ I) buf_in[:, :, :, :, element]
@inline function add_gauss_weak_form_3d!(buf_out, A1, A2, A3, buf_in, element, dg, cache)
    tid = Threads.threadid()
    in_gauss = cache.gauss_volume_u_threaded[tid]
    tmp1 = cache.gauss_volume_tmp_threaded[tid]
    tmp2 = cache.gauss_volume_tmp2_threaded[tid]
    contrib = cache.gauss_volume_out_threaded[tid]
    multiply_dimensionwise!(in_gauss, cache.gauss_volume_interp,
                            view(buf_in, :, :, :, :, element), tmp1, tmp2)
    multiply_dimensionwise!(contrib, A1, A2, A3, in_gauss, tmp1, tmp2)
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg), v in axes(buf_out, 1)
        buf_out[v, i, j, k, element] += contrib[v, i, j, k]
    end
    return nothing
end

function calc_volume_integral_gradient!(gradients, u_transformed, mesh::TreeMesh{3},
                                        equations_parabolic::AbstractEquationsParabolic,
                                        dg::DGSEMLGLGaussQuadrature, cache)
    Q = cache.gauss_volume_Qhat
    R = cache.gauss_volume_R
    gradients_x, gradients_y, gradients_z = gradients
    @threaded for element in eachelement(dg, cache)
        set_zero_element!(gradients_x, element)
        set_zero_element!(gradients_y, element)
        set_zero_element!(gradients_z, element)
        add_gauss_weak_form_3d!(gradients_x, Q, R, R, u_transformed, element, dg, cache)
        add_gauss_weak_form_3d!(gradients_y, R, Q, R, u_transformed, element, dg, cache)
        add_gauss_weak_form_3d!(gradients_z, R, R, Q, u_transformed, element, dg, cache)
    end
    return nothing
end

function calc_volume_integral!(du, flux_parabolic, mesh::TreeMesh{3},
                               equations_parabolic::AbstractEquationsParabolic,
                               dg::DGSEMLGLGaussQuadrature, cache)
    Q = cache.gauss_volume_Qhat
    R = cache.gauss_volume_R
    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic
    @threaded for element in eachelement(dg, cache)
        add_gauss_weak_form_3d!(du, Q, R, R, flux_parabolic_x, element, dg, cache)
        add_gauss_weak_form_3d!(du, R, Q, R, flux_parabolic_y, element, dg, cache)
        add_gauss_weak_form_3d!(du, R, R, Q, flux_parabolic_z, element, dg, cache)
    end
    return nothing
end

# Normal component of the parabolic flux, interpolated to the Gauss face nodes
function prolong2interfaces!(cache, flux_parabolic::Tuple, mesh::TreeMesh{3},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DGSEMLGLGaussQuadrature)
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces
    interfaces_u = interfaces.u
    I_lg = cache.gauss_volume_interp
    # Do not index `flux_parabolic` inside `@threaded`: the name shadows
    # `Trixi.flux_parabolic`, so Polyester would capture it in a closure.
    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic

    @threaded for interface in eachinterface(dg, cache)
        tid = Threads.threadid()
        face_in = cache.gauss_face_in_threaded[tid]
        face_out = cache.gauss_face_out_threaded[tid]
        face_tmp = cache.gauss_face_tmp_threaded[tid]
        orientation = orientations[interface]
        flux_normal = orientation == 1 ? flux_parabolic_x :
                      (orientation == 2 ? flux_parabolic_y : flux_parabolic_z)
        for side in 1:2
            element = neighbor_ids[side, interface]
            direction = side == 1 ? 2 * orientation : 2 * orientation - 1
            gauss_face_trace_3d!(face_out, face_in, face_tmp, flux_normal, element, direction, I_lg,
                                 equations_parabolic, dg, Val(false))
            for b in eachnode(dg), a in eachnode(dg),
                v in eachvariable(equations_parabolic)

                interfaces_u[side, v, a, b, interface] = face_out[v, a, b]
            end
        end
    end

    return nothing
end

function calc_surface_integral_gradient!(gradients, mesh::TreeMesh{3},
                                         equations_parabolic::AbstractEquationsParabolic,
                                         dg::DGSEMLGLGaussQuadrature, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements
    L = cache.gauss_face_lift
    n = nnodes(dg)
    factor = inverse_weights[1]

    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        face_in = cache.gauss_face_in_threaded[tid]
        face_out = cache.gauss_face_out_threaded[tid]
        face_tmp = cache.gauss_face_tmp_threaded[tid]
        for direction in 1:6
            for b in eachnode(dg), a in eachnode(dg),
                v in eachvariable(equations_parabolic)

                face_in[v, a, b] = surface_flux_values[v, a, b, direction, element]
            end
            tensor_face_apply!(face_out, L, face_in, face_tmp)
            gradients_dir = gradients[(direction + 1) >> 1]
            face_sign = iseven(direction) ? 1 : -1
            for b in eachnode(dg), a in eachnode(dg)
                scale = face_sign * factor * inverse_weights[a] * inverse_weights[b]
                i, j, k = lgl_face_node_indices_3d(direction, a, b, n)
                for v in eachvariable(equations_parabolic)
                    gradients_dir[v, i, j, k, element] = gradients_dir[v, i, j, k,
                                                                       element] +
                                                         scale * face_out[v, a, b]
                end
            end
        end
    end

    return nothing
end

###############################################################################
# ECAV entropy residual: LGL volume term Σ ω v·du_vol plus Σ_faces Q_G[ψ(u(I v_face))·n]
# with the same Gauss face traces and weights as the SAT.

function calc_volume_entropy_residual(du, u, element, mesh::TreeMesh{3}, equations,
                                      dg::DGSEMLGLGaussQuadrature, cache,
                                      hanging_faces = nothing)
    weights = dg.basis.weights
    volume_integral_du_entropy = zero(real(dg))
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, k, element)
        du_node = get_node_vars(du, equations, dg, i, j, k, element)
        volume_integral_du_entropy = volume_integral_du_entropy +
                                     dot(cons2entropy(u_node, equations), du_node) *
                                     weights[i] * weights[j] * weights[k]
    end

    gauss_weights = cache.gauss_face_weights
    face_normals = (SVector(-1.0f0, 0.0f0, 0.0f0), SVector(1.0f0, 0.0f0, 0.0f0),
                    SVector(0.0f0, -1.0f0, 0.0f0), SVector(0.0f0, 1.0f0, 0.0f0),
                    SVector(0.0f0, 0.0f0, -1.0f0), SVector(0.0f0, 0.0f0, 1.0f0))
    tid = Threads.threadid()
    face_in = cache.gauss_face_in_threaded[tid]
    face_out = cache.gauss_face_out_threaded[tid]
    face_tmp = cache.gauss_face_tmp_threaded[tid]
    projection = Val(uses_entropy_projection(dg.surface_integral))
    surface_integral_entropy_potential = zero(real(dg))
    for direction in 1:6
        gauss_face_trace_3d!(face_out, face_in, face_tmp, u, element, direction,
                             cache.gauss_volume_interp, equations, dg, projection)
        normal = face_normals[direction]
        for b in eachnode(dg), a in eachnode(dg)
            u_face = get_face_buffer_vars(face_out, equations, a, b)
            surface_integral_entropy_potential = surface_integral_entropy_potential +
                                                 gauss_weights[a] * gauss_weights[b] *
                                                 entropy_potential(u_face, normal,
                                                                   equations)
        end
    end

    # scaling to the physical element, see the LGL `TreeMesh{3}` version
    jacobian_1d = inv(cache.elements.inverse_jacobian[element])
    return (volume_integral_du_entropy + surface_integral_entropy_potential) *
           jacobian_1d * jacobian_1d
end

###############################################################################
# Parabolic part at the Gauss points (`LGL_GAUSS_PARABOLIC_AT_GAUSS[] = true`):
# LGL -> Gauss gradient variables and Gauss -> LGL lift for the shared driver
# `rhs_parabolic_gauss!` (lgl_gauss_parabolic_at_gauss.jl)

# u_transformed[:, :, :, :, element] = (I ⊗ I ⊗ I) w(u_L), w the gradient variables
# (the entropy variables for `GradientVariablesEntropy`)
function lgl_to_gauss_gradient_variables!(u_transformed, u, mesh::TreeMesh{3},
                                          equations_parabolic, dg, cache)
    transformation = gradient_variable_transformation(equations_parabolic)
    I_lg = cache.gauss_volume_interp
    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        w_lgl = cache.gauss_volume_f_threaded[tid]
        tmp1 = cache.gauss_volume_tmp_threaded[tid]
        tmp2 = cache.gauss_volume_tmp2_threaded[tid]
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations_parabolic, dg, i, j, k, element)
            w_node = transformation(u_node, equations_parabolic)
            for v in eachvariable(equations_parabolic)
                w_lgl[v, i, j, k] = w_node[v]
            end
        end
        multiply_dimensionwise!(view(u_transformed, :, :, :, :, element), I_lg, w_lgl,
                                tmp1, tmp2)
    end
    return nothing
end

# du[:, :, :, :, element] += (R ⊗ R ⊗ R) du_gauss[:, :, :, :, element],
# R = W_L^{-1} I^T W_G
function lift_gauss_to_lgl!(du, du_gauss, mesh::TreeMesh{3}, dg, cache)
    R = cache.gauss_volume_R
    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        contrib = cache.gauss_volume_out_threaded[tid]
        tmp1 = cache.gauss_volume_tmp_threaded[tid]
        tmp2 = cache.gauss_volume_tmp2_threaded[tid]
        multiply_dimensionwise!(contrib, R, view(du_gauss, :, :, :, :, element), tmp1,
                                tmp2)
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg),
            v in axes(du, 1)

            du[v, i, j, k, element] += contrib[v, i, j, k]
        end
    end
    return nothing
end

end # @muladd
