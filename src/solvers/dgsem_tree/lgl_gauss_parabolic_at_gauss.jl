# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Parabolic part of `rhs_combined!` at the Gauss points for LGL storage with a
# Gauss-quadrature volume integral (`VolumeIntegralWeakFormGauss`) on `TreeMesh{1,2,3}`.
# Set before the semidiscretization is created (read in `create_cache`):
# - `false`: gradient variables, gradients and parabolic fluxes live at the LGL nodes
#   (gradient/divergence by Gauss quadrature in 2D/3D, LGL collocation in 1D), and the
#   ECAV dissipation D_K = Σ_LGL ω g⋅f uses the LGL weights.
# - `true`: everything parabolic lives at the Gauss points. With v_G = I v(u_L), the
#   Gauss DGSEM (exact Gauss mass W_G) computes the LDG gradient g_G, the AV and
#   physical fluxes f(v_G, g_G) pointwise at the Gauss points, the ECAV dissipation
#   D_K = Σ_G w_G g_G⋅f_G, and the divergence du_G; du_G is lifted onto the LGL nodes
#   with R = W_L^{-1} I^T W_G per direction. Since v_L^T W_L (R ⊗ ...) du_G = v_G^T W_G du_G,
#   the AV entropy production still equals Σ_K min(0, r_K) exactly.
# Only `ecav_choice = :ecav` and meshes without AMR (the Gauss cache is built once).
const LGL_GAUSS_PARABOLIC_AT_GAUSS = Ref(false)
# name used by the 3D scripts
const LGL_GAUSS_PARABOLIC_AT_GAUSS_3D = LGL_GAUSS_PARABOLIC_AT_GAUSS

function create_gauss_parabolic_cache(mesh::TreeMesh, equations, dg::DG, uEltype)
    RealT = real(dg.basis)
    basis_gauss = GaussLegendreBasis(RealT, polydeg(dg.basis))
    dg_gauss = DGSEM(basis_gauss,
                     SurfaceIntegralWeakForm(dg.surface_integral.surface_flux),
                     VolumeIntegralWeakForm(),
                     MortarEntropy(basis_gauss; nodes = :gauss,
                                   reverse_quadrature = :gauss))
    cache_gauss = create_cache_hyperbolic(mesh, equations, dg_gauss, RealT, uEltype)
    n = nnodes(dg)
    du_gauss = Array{uEltype, ndims(mesh) + 2}(undef, nvariables(equations),
                                                ntuple(_ -> n, ndims(mesh))...,
                                                nelements(cache_gauss.elements))
    return (; dg = dg_gauss, cache = cache_gauss, du = du_gauss)
end

gauss_parabolic_cache_or_nothing(mesh, equations, dg, uEltype) =
    LGL_GAUSS_PARABOLIC_AT_GAUSS[] ?
    create_gauss_parabolic_cache(mesh, equations, dg, uEltype) : nothing

has_gauss_parabolic(cache) = haskey(cache, :gauss_parabolic) &&
                             cache.gauss_parabolic !== nothing

# Shared parabolic terms, ECAV and physical viscosity of `rhs_combined!`, computed with
# the Gauss DGSEM on v_G = I v(u_L) and lifted onto the LGL nodes.
function rhs_parabolic_gauss!(du, u, t, mesh::TreeMesh, equations, equations_parabolic,
                              equations_artificial_viscosity,
                              boundary_conditions_parabolic, dg, parabolic_scheme,
                              cache, cache_parabolic, entropy_residual)
    (; u_transformed, flux_parabolic, gradients) = cache_parabolic.parabolic_container
    if cache.ecav_choice != :ecav
        throw(ArgumentError("`LGL_GAUSS_PARABOLIC_AT_GAUSS` supports only " *
                            "`ecav_choice = :ecav`, got $(repr(cache.ecav_choice))"))
    end
    dg_gauss = cache.gauss_parabolic.dg
    cache_gauss = cache.gauss_parabolic.cache
    du_gauss = cache.gauss_parabolic.du
    if nelements(cache_gauss.elements) != nelements(dg, cache)
        throw(ArgumentError("`LGL_GAUSS_PARABOLIC_AT_GAUSS` does not support a changing " *
                            "mesh (AMR): the Gauss cache has " *
                            "$(nelements(cache_gauss.elements)) elements, the solution " *
                            "$(nelements(dg, cache))"))
    end

    @trixi_timeit timer() "transform variables (Gauss)" begin
        lgl_to_gauss_gradient_variables!(u_transformed, u, mesh, equations_parabolic,
                                         dg, cache)
    end

    @trixi_timeit timer() "calculate gradient (Gauss)" begin
        calc_gradient!(nothing, gradients, u_transformed, t, mesh, equations_parabolic,
                       boundary_conditions_parabolic, dg_gauss, parabolic_scheme,
                       cache_gauss)
    end

    @trixi_timeit timer() "calculate AV viscous fluxes (Gauss)" begin
        calc_parabolic_fluxes!(flux_parabolic, gradients, u_transformed, mesh,
                               equations_artificial_viscosity, dg_gauss, cache_gauss)
    end

    # D_K with the Gauss weights of `dg_gauss`; coefficients, Jacobian and output of
    # the LGL `cache`
    calc_ecav_coefficients!(flux_parabolic, gradients, entropy_residual, equations,
                            mesh, dg_gauss, cache)

    @trixi_timeit timer() "calculate viscous fluxes (Gauss)" begin
        accum_viscous_fluxes!(flux_parabolic, gradients, u_transformed, mesh,
                              equations_parabolic, dg_gauss, cache_gauss)
    end

    set_zero!(du_gauss, dg_gauss, cache_gauss)
    @trixi_timeit timer() "calc divergence (Gauss)" begin
        calc_divergence!(du_gauss, flux_parabolic, u, mesh, equations_parabolic,
                         boundary_conditions_parabolic, dg_gauss, parabolic_scheme,
                         cache_gauss, t)
    end

    @trixi_timeit timer() "lift Gauss to LGL" begin
        lift_gauss_to_lgl!(du, du_gauss, mesh, dg, cache)
    end

    return nothing
end

###############################################################################
# LGL -> Gauss gradient variables and Gauss -> LGL lift, 1D and 2D
# (3D: dg_3d_lgl_gauss_quadrature.jl)

# u_transformed[:, :, element] = I w(u_L), w the gradient variables
function lgl_to_gauss_gradient_variables!(u_transformed, u, mesh::TreeMesh{1},
                                          equations_parabolic, dg, cache)
    transformation = gradient_variable_transformation(equations_parabolic)
    I_lg = cache.gauss_volume_interp
    @threaded for element in eachelement(dg, cache)
        w_lgl = cache.gauss_volume_f_threaded[Threads.threadid()]
        for i in eachnode(dg)
            u_node = get_node_vars(u, equations_parabolic, dg, i, element)
            set_node_vars!(w_lgl, transformation(u_node, equations_parabolic),
                           equations_parabolic, dg, i)
        end
        for q in eachnode(dg)
            acc = I_lg[q, 1] * get_node_vars(w_lgl, equations_parabolic, dg, 1)
            for i in 2:nnodes(dg)
                acc = acc + I_lg[q, i] * get_node_vars(w_lgl, equations_parabolic, dg, i)
            end
            set_node_vars!(u_transformed, acc, equations_parabolic, dg, q, element)
        end
    end
    return nothing
end

# du[:, :, element] += R du_gauss[:, :, element], R = W_L^{-1} I^T W_G
function lift_gauss_to_lgl!(du, du_gauss, mesh::TreeMesh{1}, dg, cache)
    R = cache.gauss_volume_R
    @threaded for element in eachelement(dg, cache)
        for i in eachnode(dg), q in eachnode(dg), v in axes(du, 1)
            du[v, i, element] += R[i, q] * du_gauss[v, q, element]
        end
    end
    return nothing
end

# u_transformed[:, :, :, element] = (I ⊗ I) w(u_L)
function lgl_to_gauss_gradient_variables!(u_transformed, u, mesh::TreeMesh{2},
                                          equations_parabolic, dg, cache)
    transformation = gradient_variable_transformation(equations_parabolic)
    I_lg = cache.gauss_volume_interp
    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        w_lgl = cache.gauss_volume_f_threaded[tid]
        tmp = cache.gauss_volume_tmp_threaded[tid]
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations_parabolic, dg, i, j, element)
            w_node = transformation(u_node, equations_parabolic)
            for v in eachvariable(equations_parabolic)
                w_lgl[v, i, j] = w_node[v]
            end
        end
        multiply_dimensionwise!(view(u_transformed, :, :, :, element), I_lg, w_lgl, tmp)
    end
    return nothing
end

# du[:, :, :, element] += (R ⊗ R) du_gauss[:, :, :, element]
function lift_gauss_to_lgl!(du, du_gauss, mesh::TreeMesh{2}, dg, cache)
    R = cache.gauss_volume_R
    @threaded for element in eachelement(dg, cache)
        tid = Threads.threadid()
        contrib = cache.gauss_volume_out_threaded[tid]
        tmp = cache.gauss_volume_tmp_threaded[tid]
        multiply_dimensionwise!(contrib, R, view(du_gauss, :, :, :, element), tmp)
        for j in eachnode(dg), i in eachnode(dg), v in axes(du, 1)
            du[v, i, j, element] += contrib[v, i, j]
        end
    end
    return nothing
end
end # @muladd
