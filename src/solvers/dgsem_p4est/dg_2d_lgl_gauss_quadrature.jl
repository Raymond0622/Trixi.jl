# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# LGL storage with Gauss-quadrature weak forms on a conforming curved `P4estMesh{2}`:
#   DGSEM(LobattoLegendreBasis(N),
#         SurfaceIntegralWeakFormGauss(surface_flux; entropy_projection = true),
#         VolumeIntegralWeakFormGauss(; entropy_projection = true),
#         MortarEntropy(basis; nodes = :gauss))
# as on `TreeMesh{2}` (see `dgsem_tree/dg_2d.jl` and `dgsem_tree/dg_2d_parabolic.jl`).
#
# Geometry: the contravariant vectors `Ja^i` (and the node coordinates) are polynomials
# of degree N stored at the LGL nodes. They are interpolated to the Gauss volume points
# and to the Gauss face nodes, where the outward normals are `±Ja^i` (as in
# `get_normal_direction`). The Gauss rules integrate `Ja^i ⋅ ∇φ` and `φ Ja^i ⋅ n` exactly,
# so constant states are preserved.
#
# Volume terms (lumped LGL mass `M = W_LGL J_LGL`, applied by `apply_jacobian!`):
#   hyperbolic:  du += (Q̂ ⊗ R) (Ja^1 ⋅ f)(u_G) + (R ⊗ Q̂) (Ja^2 ⋅ f)(u_G),
#                u_G = u((I ⊗ I) v(u_L))  (entropy projection)
# Faces: Riemann fluxes at the Gauss face nodes with the traces `u(I v(u_face))` and
# the interpolated normals, lifted with `L = I^T W_G` and the lumped `M^{-1}`.
#
# Parabolic terms: the divergence is the Gauss-quadrature weak form (as above with the
# precomputed parabolic fluxes interpolated to the Gauss points). The gradient is the
# strong form with the same quadrature,
#   J M g_x = (I ⊗ I)^T W_G [Ja11 ∂ξ v_h + Ja21 ∂η v_h]_G + Σ_faces L ((v̂ - v⁻) n_x)_G,
# i.e., the exact adjoint of the volume part of the divergence. Hence
#   Σ v ⋅ (M du_AV) = -Σ σ ⋅ (M g) + interface terms that cancel (BR1, LDG)
# on curved elements as well, which the ECAV coefficient relies on. On affine elements,
# this strong-form gradient equals the weak-form gradient used on `TreeMesh{2}`
# (the Gauss rules integrate the products exactly).

function create_cache_volume_integral(mesh::P4estMesh{2}, equations,
                                      volume_integral::VolumeIntegralWeakFormGauss,
                                      dg::DG, cache_containers, uEltype)
    if !(dg.surface_integral isa SurfaceIntegralWeakFormGauss &&
         mortar_uses_gauss_nodes(dg))
        throw(ArgumentError("`VolumeIntegralWeakFormGauss` on a `P4estMesh{2}` requires " *
                            "`SurfaceIntegralWeakFormGauss` and " *
                            "`MortarEntropy(basis; nodes = :gauss)`."))
    end

    (; elements) = cache_containers
    RealT = real(dg)
    n = nnodes(dg)
    nvars = nvariables(equations)
    n_elements = nelements(elements)
    I_lg, Qhat, R = gauss_volume_quadrature_operators(dg.basis)
    D_lg = I_lg * dg.basis.derivative_matrix
    gauss_face_lift = gauss_face_lift_from_gauss_nodes(dg.basis)

    # Ja^i at the Gauss volume points: [component, i, q1, q2, element]
    gauss_contravariant_vectors = Array{RealT}(undef, 2, 2, n, n, n_elements)
    # outward normals and coordinates at the Gauss face nodes (element-local face
    # order): [component, k, direction, element]
    gauss_face_normals = Array{RealT}(undef, 2, n, 4, n_elements)
    gauss_face_coordinates = Array{RealT}(undef, 2, n, 4, n_elements)
    tmp = Array{RealT}(undef, 1, n, n)
    tmp_out = Array{RealT}(undef, 1, n, n)
    for element in 1:n_elements
        for orientation in 1:2, d in 1:2
            for j in 1:n, i in 1:n
                tmp_out[1, i, j] = elements.contravariant_vectors[d, orientation, i, j,
                                                                  element]
            end
            data_out = Array{RealT}(undef, 1, n, n)
            multiply_dimensionwise!(data_out, I_lg, tmp_out, tmp)
            for j in 1:n, i in 1:n
                gauss_contravariant_vectors[d, orientation, i, j, element] = data_out[1,
                                                                                      i,
                                                                                      j]
            end
        end
        for direction in 1:4
            normals = [get_normal_direction(direction, elements.contravariant_vectors,
                                            lgl_face_node(direction, l, n)..., element)
                       for l in 1:n]
            coordinates = [SVector(elements.node_coordinates[1,
                                                             lgl_face_node(direction, l,
                                                                           n)...,
                                                             element],
                                   elements.node_coordinates[2,
                                                             lgl_face_node(direction, l,
                                                                           n)...,
                                                             element])
                           for l in 1:n]
            for k in 1:n
                normal_k = sum(I_lg[k, l] * normals[l] for l in 1:n)
                x_k = sum(I_lg[k, l] * coordinates[l] for l in 1:n)
                gauss_face_normals[:, k, direction, element] .= normal_k
                gauss_face_coordinates[:, k, direction, element] .= x_k
            end
        end
    end

    A3d = Array{uEltype, 3}
    buffer() = [A3d(undef, nvars, n, n) for _ in 1:Threads.maxthreadid()]
    gauss_volume_entropy_projection = Val(uses_entropy_projection(volume_integral))
    return (; gauss_volume_interp = I_lg, gauss_volume_Qhat = Qhat,
            gauss_volume_R = R, gauss_volume_D = D_lg, gauss_face_lift,
            gauss_volume_u_threaded = buffer(), gauss_volume_f_threaded = buffer(),
            gauss_volume_tmp_threaded = buffer(), gauss_volume_out_threaded = buffer(),
            gauss_volume_aux_threaded = buffer(),
            gauss_volume_entropy_projection,
            gauss_contravariant_vectors, gauss_face_normals, gauss_face_coordinates)
end

# Volume indices of the `l`-th LGL node of face `direction` in element-local face order
# (directions 1: -ξ, 2: +ξ, 3: -η, 4: +η, as in `surface_flux_values`)
@inline function lgl_face_node(direction, l, n)
    if direction == 1
        return 1, l
    elseif direction == 2
        return n, l
    elseif direction == 3
        return l, 1
    else
        return l, n
    end
end

@inline function gauss_face_normal(cache, k, direction, element)
    (; gauss_face_normals) = cache
    return SVector(gauss_face_normals[1, k, direction, element],
                   gauss_face_normals[2, k, direction, element])
end

@inline function gauss_face_node_coordinates(cache, k, direction, element)
    (; gauss_face_coordinates) = cache
    return SVector(gauss_face_coordinates[1, k, direction, element],
                   gauss_face_coordinates[2, k, direction, element])
end

@inline function gauss_contravariant_vector(cache, orientation, i, j, element)
    (; gauss_contravariant_vectors) = cache
    return SVector(gauss_contravariant_vectors[1, orientation, i, j, element],
                   gauss_contravariant_vectors[2, orientation, i, j, element])
end

# Volume indices of the `l`-th node of a face given by P4est `node_indices`
# ("delayed indexing", see `index_to_start_step_2d`)
@inline function p4est_face_node(indices, l, index_range)
    i_start, i_step = index_to_start_step_2d(indices[1], index_range)
    j_start, j_step = index_to_start_step_2d(indices[2], index_range)
    return i_start + (l - 1) * i_step, j_start + (l - 1) * j_step
end

# Gauss face trace at node `k` from the LGL face values `values[l]` (`NTuple` of
# `SVector`s): `u(Σ_l I[k, l] v(u_l))` (`values` hold `v(u_l)`) or `Σ_l I[k, l] u_l`
@inline function gauss_face_trace(values, I_lg, k, equations, ::Val{true})
    w = I_lg[k, 1] * values[1]
    for l in 2:length(values)
        w = w + I_lg[k, l] * values[l]
    end
    return entropy2cons(w, equations)
end

@inline function gauss_face_trace(values, I_lg, k, equations, ::Val{false})
    w = I_lg[k, 1] * values[1]
    for l in 2:length(values)
        w = w + I_lg[k, l] * values[l]
    end
    return w
end

# Entropy projection for the hyperbolic traces only. The parabolic gradient reuses the
# hyperbolic `prolong2interfaces!` / `prolong2boundaries!` with the (already
# transformed) gradient variables, which are interpolated linearly.
@inline function gauss_trace_projection(equations, dg)
    return Val(uses_entropy_projection(dg.surface_integral))
end
@inline gauss_trace_projection(::AbstractEquationsParabolic, dg) = Val(false)

@inline gauss_trace_transform(u_node, equations, ::Val{true}) = cons2entropy(u_node,
                                                                             equations)
@inline gauss_trace_transform(u_node, equations, ::Val{false}) = u_node

@inline function lgl_face_values(u, indices, element, equations, dg, projection)
    index_range = eachnode(dg)
    return ntuple(Val(nnodes(dg))) do l
        i, j = p4est_face_node(indices, l, index_range)
        gauss_trace_transform(get_node_vars(u, equations, dg, i, j, element), equations,
                              projection)
    end
end

###############################################################################
# Hyperbolic volume integral

Base.@propagate_inbounds function weak_form_gauss_kernel!(du, u,
                                                          element,
                                                          ::Type{<:P4estMesh{2}},
                                                          have_nonconservative_terms::False,
                                                          equations,
                                                          dg::DGSEM, cache,
                                                          alpha = true)
    @unpack gauss_volume_interp, gauss_volume_Qhat, gauss_volume_R = cache
    tid = Threads.threadid()
    u_gauss = cache.gauss_volume_u_threaded[tid]
    f_gauss = cache.gauss_volume_f_threaded[tid]
    tmp = cache.gauss_volume_tmp_threaded[tid]
    contrib = cache.gauss_volume_out_threaded[tid]

    interpolate_gauss_volume_states!(u_gauss, f_gauss, tmp, u, element, equations, dg,
                                     gauss_volume_interp,
                                     cache.gauss_volume_entropy_projection)

    for (orientation, A, B) in ((1, gauss_volume_Qhat, gauss_volume_R),
                                (2, gauss_volume_R, gauss_volume_Qhat))
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u_gauss, equations, dg, i, j)
            Ja = gauss_contravariant_vector(cache, orientation, i, j, element)
            set_node_vars!(f_gauss, flux(u_node, Ja, equations), equations, dg, i, j)
        end
        multiply_dimensionwise!(contrib, A, B, f_gauss, tmp)
        for j in eachnode(dg), i in eachnode(dg)
            for v in eachvariable(equations)
                du[v, i, j, element] = du[v, i, j, element] + alpha * contrib[v, i, j]
            end
        end
    end

    return nothing
end

###############################################################################
# Hyperbolic (and parabolic gradient) traces at the Gauss face nodes

function prolong2interfaces!(backend::Nothing, cache, u, mesh::P4estMesh{2}, equations,
                             dg::DGSEMLGLGaussQuadrature)
    @unpack interfaces = cache
    @unpack neighbor_ids, node_indices = interfaces
    interfaces_u = interfaces.u
    I_lg = cache.gauss_volume_interp
    projection = gauss_trace_projection(equations, dg)

    @threaded for interface in eachinterface(dg, cache)
        for side in 1:2
            element = neighbor_ids[side, interface]
            values = lgl_face_values(u, node_indices[side, interface], element,
                                     equations, dg, projection)
            for k in eachnode(dg)
                u_k = gauss_face_trace(values, I_lg, k, equations, projection)
                for v in eachvariable(equations)
                    interfaces_u[side, v, k, interface] = u_k[v]
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::P4estMesh{2},
                              have_nonconservative_terms::False,
                              equations, surface_integral,
                              dg::DGSEMLGLGaussQuadrature, cache)
    @unpack neighbor_ids, node_indices = cache.interfaces
    MeshT = typeof(mesh)
    SolverT = typeof(dg)
    n = nnodes(dg)

    @threaded for interface in eachinterface(dg, cache)
        primary_element = neighbor_ids[1, interface]
        primary_direction = indices2direction(node_indices[1, interface])
        secondary_element = neighbor_ids[2, interface]
        secondary_indices = node_indices[2, interface]
        secondary_direction = indices2direction(secondary_indices)
        backward = :i_backward in secondary_indices

        for k in eachnode(dg)
            normal_direction = gauss_face_normal(cache, k, primary_direction,
                                                 primary_element)
            node_secondary = backward ? n + 1 - k : k
            calc_interface_flux!(surface_flux_values, MeshT, have_nonconservative_terms,
                                 equations, surface_integral, SolverT,
                                 cache.interfaces.u, interface, normal_direction, k,
                                 primary_direction, primary_element,
                                 node_secondary, secondary_direction,
                                 secondary_element)
        end
    end

    return nothing
end

function prolong2boundaries!(backend::Nothing, cache, u, mesh::P4estMesh{2},
                             equations, dg::DGSEMLGLGaussQuadrature)
    @unpack boundaries = cache
    I_lg = cache.gauss_volume_interp
    projection = gauss_trace_projection(equations, dg)

    @threaded for boundary in eachboundary(dg, cache)
        element = boundaries.neighbor_ids[boundary]
        values = lgl_face_values(u, boundaries.node_indices[boundary], element,
                                 equations, dg, projection)
        for k in eachnode(dg)
            u_k = gauss_face_trace(values, I_lg, k, equations, projection)
            for v in eachvariable(equations)
                boundaries.u[v, k, boundary] = u_k[v]
            end
        end
    end

    return nothing
end

function calc_boundary_flux!(backend::Nothing, cache, t, boundary_condition::BC,
                             boundary_indexing, mesh::P4estMesh{2},
                             equations, surface_integral,
                             dg::DGSEMLGLGaussQuadrature) where {BC}
    @unpack boundaries = cache
    @unpack surface_flux_values = cache.elements
    @unpack surface_flux = surface_integral

    @threaded for local_index in eachindex(boundary_indexing)
        boundary = boundary_indexing[local_index]
        element = boundaries.neighbor_ids[boundary]
        direction = indices2direction(boundaries.node_indices[boundary])

        for k in eachnode(dg)
            u_inner = get_node_vars(boundaries.u, equations, dg, k, boundary)
            normal_direction = gauss_face_normal(cache, k, direction, element)
            x = gauss_face_node_coordinates(cache, k, direction, element)
            flux_ = boundary_condition(u_inner, normal_direction, x, t, surface_flux,
                                       equations)
            for v in eachvariable(equations)
                surface_flux_values[v, k, direction, element] = flux_[v]
            end
        end
    end

    return nothing
end

# Gauss SAT: `du_face(l) += ω_end⁻¹ ω_l⁻¹ Σ_k L[l, k] f*_k` with `L = I^T W_G`. All fluxes
# are computed with outward-pointing normals; the missing "-" is taken care of by
# `apply_jacobian!` (as for the LGL `SurfaceIntegralWeakForm`). Also used for the
# divergence of the parabolic fluxes.
function calc_surface_integral!(backend::Nothing, du, u, mesh::P4estMesh{2},
                                equations, surface_integral::SurfaceIntegralWeakFormGauss,
                                dg::DGSEMLGLGaussQuadrature, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements
    L = cache.gauss_face_lift
    factor = inverse_weights[1]
    n = nnodes(dg)

    @threaded for element in eachelement(dg, cache)
        for l in eachnode(dg)
            scale = factor * inverse_weights[l]
            for v in eachvariable(equations)
                g1 = g2 = g3 = g4 = zero(eltype(du))
                for k in eachnode(dg)
                    g1 += L[l, k] * surface_flux_values[v, k, 1, element]
                    g2 += L[l, k] * surface_flux_values[v, k, 2, element]
                    g3 += L[l, k] * surface_flux_values[v, k, 3, element]
                    g4 += L[l, k] * surface_flux_values[v, k, 4, element]
                end
                du[v, 1, l, element] = du[v, 1, l, element] + g1 * scale
                du[v, n, l, element] = du[v, n, l, element] + g2 * scale
                du[v, l, 1, element] = du[v, l, 1, element] + g3 * scale
                du[v, l, n, element] = du[v, l, n, element] + g4 * scale
            end
        end
    end

    return nothing
end

###############################################################################
# ECAV entropy residual: Σ ω v ⋅ du_volume + Gauss quadrature of ψ ⋅ n with the same
# (entropy-projected) face traces and normals as the Gauss SAT. For a constant state,
# both vanish (Σ_faces Q_G[n] = 0 by the metric identities).

function calc_volume_entropy_residual(du, u, element, mesh::P4estMesh{2},
                                      equations, dg::DGSEMLGLGaussQuadrature, cache)
    (; weights) = dg.basis
    I_lg = cache.gauss_volume_interp
    _, gauss_weights = gauss_nodes_weights(nnodes(dg), real(dg))
    projection = Val(uses_entropy_projection(dg.surface_integral))
    n = nnodes(dg)

    volume_integral_du_entropy = zero(real(dg))
    for j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, element)
        du_node = get_node_vars(du, equations, dg, i, j, element)
        volume_integral_du_entropy += dot(cons2entropy(u_node, equations), du_node) *
                                      weights[i] * weights[j]
    end

    surface_integral_entropy_potential = zero(real(dg))
    for direction in 1:4
        values = ntuple(Val(nnodes(dg))) do l
            i, j = lgl_face_node(direction, l, n)
            gauss_trace_transform(get_node_vars(u, equations, dg, i, j, element),
                                  equations, projection)
        end
        for k in eachnode(dg)
            u_k = gauss_face_trace(values, I_lg, k, equations, projection)
            normal_direction = gauss_face_normal(cache, k, direction, element)
            surface_integral_entropy_potential += gauss_weights[k] *
                                                  entropy_potential(u_k,
                                                                    normal_direction,
                                                                    equations)
        end
    end

    return volume_integral_du_entropy + surface_integral_entropy_potential
end

###############################################################################
# Parabolic gradient (strong form with Gauss quadrature, see the top of this file)

function calc_volume_integral_gradient!(gradients, u_transformed,
                                        mesh::P4estMesh{2},
                                        equations_parabolic::AbstractEquationsParabolic,
                                        dg::DGSEMLGLGaussQuadrature, cache)
    @unpack gauss_volume_interp, gauss_volume_D, gauss_volume_R = cache
    gradients_x, gradients_y = gradients

    @threaded for element in eachelement(dg, cache)
        set_zero_element!(gradients_x, element)
        set_zero_element!(gradients_y, element)
        tid = Threads.threadid()
        d_xi = cache.gauss_volume_u_threaded[tid]
        d_eta = cache.gauss_volume_f_threaded[tid]
        tmp = cache.gauss_volume_tmp_threaded[tid]
        contrib = cache.gauss_volume_out_threaded[tid]
        g_gauss = cache.gauss_volume_aux_threaded[tid]
        u_element = view(u_transformed, :, :, :, element)

        # reference derivatives of the LGL interpolant at the Gauss points
        multiply_dimensionwise!(d_xi, gauss_volume_D, gauss_volume_interp, u_element,
                                tmp)
        multiply_dimensionwise!(d_eta, gauss_volume_interp, gauss_volume_D, u_element,
                                tmp)

        for (component, gradients_component) in ((1, gradients_x), (2, gradients_y))
            for j in eachnode(dg), i in eachnode(dg)
                Ja1 = gauss_contravariant_vector(cache, 1, i, j, element)
                Ja2 = gauss_contravariant_vector(cache, 2, i, j, element)
                g_node = Ja1[component] *
                         get_node_vars(d_xi, equations_parabolic, dg, i, j) +
                         Ja2[component] *
                         get_node_vars(d_eta, equations_parabolic, dg, i, j)
                set_node_vars!(g_gauss, g_node, equations_parabolic, dg, i, j)
            end
            # (I ⊗ I)^T W_G, divided by the lumped LGL mass
            multiply_dimensionwise!(contrib, gauss_volume_R, gauss_volume_R, g_gauss,
                                    tmp)
            for j in eachnode(dg), i in eachnode(dg), v in eachvariable(equations_parabolic)
                gradients_component[v, i, j, element] += contrib[v, i, j]
            end
        end
    end

    return nothing
end

# Interface terms of the strong-form gradient: `v̂ - v` on each side
function calc_interface_flux_gradient!(surface_flux_values,
                                       mesh::P4estMesh{2}, equations_parabolic,
                                       dg::DGSEMLGLGaussQuadrature, parabolic_scheme,
                                       cache)
    @unpack neighbor_ids, node_indices = cache.interfaces
    @unpack u = cache.interfaces
    n = nnodes(dg)

    @threaded for interface in eachinterface(dg, cache)
        primary_element = neighbor_ids[1, interface]
        primary_direction = indices2direction(node_indices[1, interface])
        secondary_element = neighbor_ids[2, interface]
        secondary_indices = node_indices[2, interface]
        secondary_direction = indices2direction(secondary_indices)
        backward = :i_backward in secondary_indices

        for k in eachnode(dg)
            normal_direction = gauss_face_normal(cache, k, primary_direction,
                                                 primary_element)
            u_ll, u_rr = get_surface_node_vars(u, equations_parabolic, dg, k, interface)
            flux_ = flux_parabolic(u_ll, u_rr, normal_direction, Gradient(),
                                   equations_parabolic, parabolic_scheme)
            node_secondary = backward ? n + 1 - k : k
            for v in eachvariable(equations_parabolic)
                surface_flux_values[v, k, primary_direction, primary_element] = flux_[v] -
                                                                                u_ll[v]
                surface_flux_values[v, node_secondary, secondary_direction,
                secondary_element] = flux_[v] - u_rr[v]
            end
        end
    end

    return nothing
end

function calc_surface_integral_gradient!(gradients, mesh::P4estMesh{2},
                                         equations_parabolic::AbstractEquationsParabolic,
                                         dg::DGSEMLGLGaussQuadrature, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements
    L = cache.gauss_face_lift
    factor = inverse_weights[1]
    n = nnodes(dg)
    gradients_x, gradients_y = gradients

    @threaded for element in eachelement(dg, cache)
        for direction in 1:4, l in eachnode(dg)
            i, j = lgl_face_node(direction, l, n)
            scale = factor * inverse_weights[l]
            for v in eachvariable(equations_parabolic)
                gx = gy = zero(eltype(gradients_x))
                for k in eachnode(dg)
                    normal_direction = gauss_face_normal(cache, k, direction, element)
                    lifted = L[l, k] * surface_flux_values[v, k, direction, element]
                    gx += lifted * normal_direction[1]
                    gy += lifted * normal_direction[2]
                end
                gradients_x[v, i, j, element] = gradients_x[v, i, j, element] +
                                                gx * scale
                gradients_y[v, i, j, element] = gradients_y[v, i, j, element] +
                                                gy * scale
            end
        end
    end

    return nothing
end

###############################################################################
# Parabolic divergence (weak form with Gauss quadrature)

function calc_volume_integral!(du, flux_parabolic, mesh::P4estMesh{2},
                               equations_parabolic::AbstractEquationsParabolic,
                               dg::DGSEMLGLGaussQuadrature, cache)
    @unpack gauss_volume_interp, gauss_volume_Qhat, gauss_volume_R = cache
    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        flux_x_gauss = cache.gauss_volume_u_threaded[tid]
        flux_y_gauss = cache.gauss_volume_f_threaded[tid]
        tmp = cache.gauss_volume_tmp_threaded[tid]
        contrib = cache.gauss_volume_out_threaded[tid]
        contravariant_flux = cache.gauss_volume_aux_threaded[tid]

        multiply_dimensionwise!(flux_x_gauss, gauss_volume_interp,
                                view(flux_parabolic_x, :, :, :, element), tmp)
        multiply_dimensionwise!(flux_y_gauss, gauss_volume_interp,
                                view(flux_parabolic_y, :, :, :, element), tmp)

        for (orientation, A, B) in ((1, gauss_volume_Qhat, gauss_volume_R),
                                    (2, gauss_volume_R, gauss_volume_Qhat))
            for j in eachnode(dg), i in eachnode(dg)
                Ja = gauss_contravariant_vector(cache, orientation, i, j, element)
                f_node = Ja[1] *
                         get_node_vars(flux_x_gauss, equations_parabolic, dg, i, j) +
                         Ja[2] *
                         get_node_vars(flux_y_gauss, equations_parabolic, dg, i, j)
                set_node_vars!(contravariant_flux, f_node, equations_parabolic, dg, i,
                               j)
            end
            multiply_dimensionwise!(contrib, A, B, contravariant_flux, tmp)
            for j in eachnode(dg), i in eachnode(dg),
                v in eachvariable(equations_parabolic)

                du[v, i, j, element] += contrib[v, i, j]
            end
        end
    end

    return nothing
end

# Normal parabolic flux `σ_h ⋅ n` at the Gauss face nodes of one side: the fluxes are
# interpolated to the Gauss nodes before the product with the (interpolated) normal.
@inline function gauss_face_normal_parabolic_flux(flux_parabolic_x, flux_parabolic_y,
                                                  indices, element, k, normal_direction,
                                                  I_lg, equations_parabolic, dg)
    index_range = eachnode(dg)
    i, j = p4est_face_node(indices, 1, index_range)
    flux_x = I_lg[k, 1] *
             get_node_vars(flux_parabolic_x, equations_parabolic, dg, i, j, element)
    flux_y = I_lg[k, 1] *
             get_node_vars(flux_parabolic_y, equations_parabolic, dg, i, j, element)
    for l in 2:nnodes(dg)
        i, j = p4est_face_node(indices, l, index_range)
        flux_x = flux_x +
                 I_lg[k, l] *
                 get_node_vars(flux_parabolic_x, equations_parabolic, dg, i, j, element)
        flux_y = flux_y +
                 I_lg[k, l] *
                 get_node_vars(flux_parabolic_y, equations_parabolic, dg, i, j, element)
    end
    return normal_direction[1] * flux_x + normal_direction[2] * flux_y
end

function prolong2interfaces!(cache, flux_parabolic::Tuple, mesh::P4estMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DGSEMLGLGaussQuadrature)
    @unpack interfaces = cache
    @unpack neighbor_ids, node_indices = interfaces
    flux_parabolic_x, flux_parabolic_y = flux_parabolic
    I_lg = cache.gauss_volume_interp
    n = nnodes(dg)

    @threaded for interface in eachinterface(dg, cache)
        primary_element = neighbor_ids[1, interface]
        primary_indices = node_indices[1, interface]
        primary_direction = indices2direction(primary_indices)
        secondary_element = neighbor_ids[2, interface]
        secondary_indices = node_indices[2, interface]
        secondary_direction = indices2direction(secondary_indices)
        backward = :i_backward in secondary_indices

        for k in eachnode(dg)
            # outward normal of the primary element
            normal_direction = gauss_face_normal(cache, k, primary_direction,
                                                 primary_element)
            flux_normal = gauss_face_normal_parabolic_flux(flux_parabolic_x,
                                                           flux_parabolic_y,
                                                           primary_indices,
                                                           primary_element, k,
                                                           normal_direction, I_lg,
                                                           equations_parabolic, dg)
            for v in eachvariable(equations_parabolic)
                interfaces.u[1, v, k, interface] = flux_normal[v]
            end

            # outward normal of the secondary element; the stored normal flux is
            # with respect to the primary normal
            node_secondary = backward ? n + 1 - k : k
            normal_direction = gauss_face_normal(cache, node_secondary,
                                                 secondary_direction,
                                                 secondary_element)
            flux_normal = gauss_face_normal_parabolic_flux(flux_parabolic_x,
                                                           flux_parabolic_y,
                                                           secondary_indices,
                                                           secondary_element, k,
                                                           normal_direction, I_lg,
                                                           equations_parabolic, dg)
            for v in eachvariable(equations_parabolic)
                interfaces.u[2, v, k, interface] = -flux_normal[v]
            end
        end
    end

    return nothing
end

function calc_interface_flux!(surface_flux_values, mesh::P4estMesh{2},
                              equations_parabolic, dg::DGSEMLGLGaussQuadrature,
                              parabolic_scheme, cache)
    @unpack neighbor_ids, node_indices = cache.interfaces
    n = nnodes(dg)

    @threaded for interface in eachinterface(dg, cache)
        primary_element = neighbor_ids[1, interface]
        primary_direction = indices2direction(node_indices[1, interface])
        secondary_element = neighbor_ids[2, interface]
        secondary_indices = node_indices[2, interface]
        secondary_direction = indices2direction(secondary_indices)
        backward = :i_backward in secondary_indices

        for k in eachnode(dg)
            normal_direction = gauss_face_normal(cache, k, primary_direction,
                                                 primary_element)
            flux_normal_ll, flux_normal_rr = get_surface_node_vars(cache.interfaces.u,
                                                                   equations_parabolic,
                                                                   dg, k, interface)
            flux_ = flux_parabolic(flux_normal_ll, flux_normal_rr, normal_direction,
                                   Divergence(), equations_parabolic, parabolic_scheme)
            node_secondary = backward ? n + 1 - k : k
            for v in eachvariable(equations_parabolic)
                surface_flux_values[v, k, primary_direction, primary_element] = flux_[v]
                surface_flux_values[v, node_secondary, secondary_direction,
                secondary_element] = -flux_[v]
            end
        end
    end

    return nothing
end

function prolong2boundaries!(cache, flux_parabolic::Tuple, mesh::P4estMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DGSEMLGLGaussQuadrature)
    @unpack boundaries = cache
    flux_parabolic_x, flux_parabolic_y = flux_parabolic
    I_lg = cache.gauss_volume_interp

    @threaded for boundary in eachboundary(dg, cache)
        element = boundaries.neighbor_ids[boundary]
        indices = boundaries.node_indices[boundary]
        direction = indices2direction(indices)
        for k in eachnode(dg)
            normal_direction = gauss_face_normal(cache, k, direction, element)
            flux_normal = gauss_face_normal_parabolic_flux(flux_parabolic_x,
                                                           flux_parabolic_y, indices,
                                                           element, k,
                                                           normal_direction, I_lg,
                                                           equations_parabolic, dg)
            for v in eachvariable(equations_parabolic)
                boundaries.u[v, k, boundary] = flux_normal[v]
            end
        end
    end

    return nothing
end

# Parabolic boundary fluxes at the Gauss face nodes. For the gradient, the strong form
# stores `v̂ - v`.
@inline gauss_boundary_gradient_jump(flux_, u_inner, ::Gradient) = flux_ - u_inner
@inline gauss_boundary_gradient_jump(flux_, u_inner, ::Divergence) = flux_

function calc_boundary_flux!(cache, t, boundary_condition_parabolic,
                             boundary_condition_indices, operator_type,
                             mesh::P4estMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             surface_integral, dg::DGSEMLGLGaussQuadrature)
    @unpack boundaries = cache
    @unpack surface_flux_values = cache.elements

    @threaded for local_index in eachindex(boundary_condition_indices)
        boundary = boundary_condition_indices[local_index]
        element = boundaries.neighbor_ids[boundary]
        direction = indices2direction(boundaries.node_indices[boundary])

        for k in eachnode(dg)
            u_inner = get_node_vars(boundaries.u, equations_parabolic, dg, k, boundary)
            normal_direction = gauss_face_normal(cache, k, direction, element)
            x = gauss_face_node_coordinates(cache, k, direction, element)
            # gradient numerical flux at the boundary is the gradient variable
            # (consistent with BR1, LDG), as for LGL
            flux_inner = u_inner
            flux_ = boundary_condition_parabolic(flux_inner, u_inner, normal_direction,
                                                 x, t, operator_type,
                                                 equations_parabolic)
            flux_ = gauss_boundary_gradient_jump(flux_, u_inner, operator_type)
            for v in eachvariable(equations_parabolic)
                surface_flux_values[v, k, direction, element] = flux_[v]
            end
        end
    end

    return nothing
end
end # @muladd
