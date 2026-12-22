mutable struct ParabolicContainer3D{uEltype <: Real,
                                    ArrayuEltype5D <: AbstractArray{uEltype, 5},
                                    VectoruEltype <: AbstractVector{uEltype}} <:
               AbstractContainer
    # [variables, nodes, nodes, nodes, elements]
    u_transformed::ArrayuEltype5D
    # each entry of the following tuples is [variables, nodes, nodes, nodes, elements]
    gradients::NTuple{3, ArrayuEltype5D}
    flux_parabolic::NTuple{3, ArrayuEltype5D}
    # SVV work arrays (filtered gradients / parabolic fluxes and the
    # intermediate result after filtering in the first direction)
    filtered_gradients::NTuple{3, ArrayuEltype5D}
    filtered_parabolic::NTuple{3, ArrayuEltype5D}
    tmp_gradient::NTuple{3, ArrayuEltype5D}
    tmp_parabolic::NTuple{3, ArrayuEltype5D}

    # internal `resize!`able storage
    _u_transformed::VectoruEltype
    # Use Tuple for outer, fixed-size datastructure
    _gradients::Tuple{VectoruEltype, VectoruEltype, VectoruEltype}
    _flux_parabolic::Tuple{VectoruEltype, VectoruEltype, VectoruEltype}
    _filtered_gradients::Tuple{VectoruEltype, VectoruEltype, VectoruEltype}
    _filtered_parabolic::Tuple{VectoruEltype, VectoruEltype, VectoruEltype}
    _tmp_gradient::Tuple{VectoruEltype, VectoruEltype, VectoruEltype}
    _tmp_parabolic::Tuple{VectoruEltype, VectoruEltype, VectoruEltype}
end

function ParabolicContainer3D{uEltype}(n_vars::Integer, n_nodes::Integer,
                                       n_elements::Integer) where {uEltype <: Real}
    new_vector() = Vector{uEltype}(undef, n_vars * n_nodes^3 * n_elements)
    new_vectors() = (new_vector(), new_vector(), new_vector())
    # Wrap the internal storage to avoid allocating the memory twice; see
    # `unsafe_wrap_or_alloc` for the handling of non-`isbits` element types.
    wrap(vector) = unsafe_wrap_or_alloc(Array, vector,
                                        (n_vars, n_nodes, n_nodes, n_nodes, n_elements))
    wrap_all(vectors) = map(wrap, vectors)

    _u_transformed = new_vector()
    _gradients = new_vectors()
    _flux_parabolic = new_vectors()
    _filtered_gradients = new_vectors()
    _filtered_parabolic = new_vectors()
    _tmp_gradient = new_vectors()
    _tmp_parabolic = new_vectors()

    return ParabolicContainer3D{uEltype, Array{uEltype, 5},
                                Vector{uEltype}}(wrap(_u_transformed),
                                                 wrap_all(_gradients),
                                                 wrap_all(_flux_parabolic),
                                                 wrap_all(_filtered_gradients),
                                                 wrap_all(_filtered_parabolic),
                                                 wrap_all(_tmp_gradient),
                                                 wrap_all(_tmp_parabolic),
                                                 _u_transformed,
                                                 _gradients,
                                                 _flux_parabolic,
                                                 _filtered_gradients,
                                                 _filtered_parabolic,
                                                 _tmp_gradient,
                                                 _tmp_parabolic)
end

function init_parabolic_container_3d(n_vars::Integer, n_nodes::Integer,
                                     n_elements::Integer,
                                     ::Type{uEltype}) where {uEltype <: Real}
    return ParabolicContainer3D{uEltype}(n_vars, n_nodes, n_elements)
end

function Adapt.parent_type(::Type{<:ParabolicContainer3D{<:Any, <:Any,
                                                         VectoruEltype}}) where {VectoruEltype}
    return VectoruEltype
end

# Only one-dimensional `Array`s are `resize!`able in Julia.
# Hence, we use `Vector`s as internal storage and `resize!`
# them whenever needed. Then, we reuse the same memory by
# `unsafe_wrap`ping multi-dimensional `Array`s around the
# internal storage.
function Base.resize!(parabolic_container::ParabolicContainer3D, equations, dg, cache)
    (; _u_transformed) = parabolic_container
    ArrayType = storage_type(parabolic_container)

    capacity = nvariables(equations) * nnodes(dg)^3 * nelements(dg, cache)
    resize!(_u_transformed, capacity)
    storages = (parabolic_container._gradients, parabolic_container._flux_parabolic, parabolic_container._filtered_gradients, parabolic_container._filtered_parabolic, parabolic_container._tmp_gradient, parabolic_container._tmp_parabolic)
    for storage in storages, dim in 1:3
        resize!(storage[dim], capacity)
    end

    array_size = (nvariables(equations), nnodes(dg), nnodes(dg), nnodes(dg), nelements(dg, cache))
    wrap(vector) = unsafe_wrap_or_alloc(ArrayType, vector, array_size)
    parabolic_container.u_transformed = wrap(_u_transformed)
    parabolic_container.gradients = map(wrap, parabolic_container._gradients)
    parabolic_container.flux_parabolic = map(wrap, parabolic_container._flux_parabolic)
    parabolic_container.filtered_gradients = map(wrap, parabolic_container._filtered_gradients)
    parabolic_container.filtered_parabolic = map(wrap, parabolic_container._filtered_parabolic)
    parabolic_container.tmp_gradient = map(wrap, parabolic_container._tmp_gradient)
    parabolic_container.tmp_parabolic = map(wrap, parabolic_container._tmp_parabolic)

    return nothing
end

# Adapt the parabolic container to a different storage type (e.g., for GPUs)
# and/or real type. The (scratch) data of the multi-dimensional arrays is not
# preserved. Instead, they are re-created by wrapping the adapted internal storage,
# similar to the other containers.
function Adapt.adapt_structure(to, parabolic_container::ParabolicContainer3D)
    _u_transformed = adapt(to, parabolic_container._u_transformed)
    _gradients = map(x -> adapt(to, x), parabolic_container._gradients)
    _flux_parabolic = map(x -> adapt(to, x), parabolic_container._flux_parabolic)
    _filtered_gradients = map(x -> adapt(to, x), parabolic_container._filtered_gradients)
    _filtered_parabolic = map(x -> adapt(to, x), parabolic_container._filtered_parabolic)
    _tmp_gradient = map(x -> adapt(to, x), parabolic_container._tmp_gradient)
    _tmp_parabolic = map(x -> adapt(to, x), parabolic_container._tmp_parabolic)

    array_size = size(parabolic_container.u_transformed)
    wrap(x) = unsafe_wrap_or_alloc(to, x, array_size)
    u_transformed = wrap(_u_transformed)

    return ParabolicContainer3D{eltype(_u_transformed), typeof(u_transformed),
                                typeof(_u_transformed)}(u_transformed,
                                                        map(wrap, _gradients),
                                                        map(wrap, _flux_parabolic),
                                                        map(wrap, _filtered_gradients),
                                                        map(wrap, _filtered_parabolic),
                                                        map(wrap, _tmp_gradient),
                                                        map(wrap, _tmp_parabolic),
                                                        _u_transformed,
                                                        _gradients,
                                                        _flux_parabolic,
                                                        _filtered_gradients,
                                                        _filtered_parabolic,
                                                        _tmp_gradient,
                                                        _tmp_parabolic)
end
