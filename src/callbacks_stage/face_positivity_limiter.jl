# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    FacePositivityLimiter(pre_limiter!::PositivityPreservingLimiterLiuZhang, semi;
                          margin = 0.1)

Limiter for a Gauss-Legendre DGSEM whose face states are reconstructed from entropy
variables, i.e., `entropy2cons(v_face)` with `v_face` extrapolated from the Gauss
volume nodes to the element faces.

For the compressible Euler equations, `v_face` is admissible if and only if its last
component `v₅ = -ρ/p` is negative. In each element, the limiter extrapolates `v₅` to all
face points (with the same boundary interpolation as the solver) and checks
`v₅,face ≤ margin * v₅(ū)`, where `ū` is the cell average. If any face point fails, all
nodal values of the element are replaced by the cell average (`θ = 0`), which makes all
face states equal to `ū`. Otherwise, the element is left unchanged.

Replacing the nodal values by the cell average preserves the cell average, and the
face states are then admissible since `ū` is admissible. The latter is ensured by the
[`PositivityPreservingLimiterLiuZhang`](@ref) `pre_limiter!`, which is applied first in
every call.

The limiting coefficient of the most recent call is stored for each element in the field
`limiting_coefficients` (`1`: unchanged, `0`: set to the cell average).

Currently implemented for [`CompressibleEulerEquations1D`](@ref) and
[`CompressibleEulerEquations2D`](@ref) on a [`TreeMesh`](@ref) with a
[`GaussLegendreBasis`](@ref).
"""
struct FacePositivityLimiter{PreLimiter <: PositivityPreservingLimiterLiuZhang,
                             RealT <: Real}
    pre_limiter!::PreLimiter
    margin::RealT
    limiting_coefficients::Vector{RealT}
end

function FacePositivityLimiter(pre_limiter!::PositivityPreservingLimiterLiuZhang,
                               semi::AbstractSemidiscretization; margin = 0.1)
    mesh, equations, dg, cache = mesh_equations_solver_cache(semi)
    check_ratio_limiter_setup(mesh, equations, dg)

    RealT = real(dg)
    margin = convert(RealT, margin)
    if !(0 <= margin < 1)
        throw(ArgumentError("`margin` must lie in [0, 1); got $margin."))
    end

    return FacePositivityLimiter(pre_limiter!, margin,
                                 ones(RealT, nelements(dg, cache)))
end

function Base.show(io::IO, limiter::FacePositivityLimiter)
    @nospecialize limiter # reduce precompilation time
    print(io, "FacePositivityLimiter(pre_limiter!=",
          Base.typename(typeof(limiter.pre_limiter!)).name,
          ", margin=", limiter.margin, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", limiter::FacePositivityLimiter)
    @nospecialize limiter # reduce precompilation time
    if get(io, :compact, false)
        show(io, limiter)
    else
        setup = Pair{String, Any}["pre_limiter!" => Base.typename(typeof(limiter.pre_limiter!)).name,
                                  "margin" => limiter.margin]
        summary_box(io, "FacePositivityLimiter", setup)
    end
end

function (limiter!::FacePositivityLimiter)(u_ode, integrator,
                                           semi::AbstractSemidiscretization, t)
    # admissible cell averages (global Liu-Zhang step) and admissible nodal values
    # (local Zhang-Shu step)
    limiter!.pre_limiter!(u_ode, integrator, semi, t)

    @trixi_timeit timer() "face positivity limiter" begin
        mesh, equations, dg, cache = mesh_equations_solver_cache(semi)
        u = wrap_array(u_ode, semi)

        # resize if the number of elements has changed (e.g., due to AMR)
        n_elements = nelements(dg, cache)
        if length(limiter!.limiting_coefficients) != n_elements
            resize!(limiter!.limiting_coefficients, n_elements)
        end

        limiter_face_positivity!(u, limiter!.limiting_coefficients, limiter!.margin,
                                 mesh, equations, dg, cache)
    end

    return nothing
end

function limiter_face_positivity!(u, limiting_coefficients, margin,
                                  mesh, equations, dg::DGSEM, cache)
    @threaded for element in eachelement(dg, cache)
        u_mean = compute_u_mean(u, element, mesh, equations, dg, cache)
        if ratio_limiter_faces_pass(u, u_mean, one(margin), margin, element,
                                    mesh, equations, dg)
            limiting_coefficients[element] = one(eltype(limiting_coefficients))
        else
            limiting_coefficients[element] = zero(eltype(limiting_coefficients))
            ratio_limiter_blend!(u, u_mean, zero(margin), element, mesh, equations, dg)
        end
    end

    return nothing
end
end # @muladd
