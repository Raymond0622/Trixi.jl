# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    project_to_admissible_set(cell_average, lower_bounds, variables,
                              equations::CompressibleEulerEquations3D)

The admissible set `ρ ≥ ρ_floor`, `ρe ≥ ρe_floor` depends on the momentum only
through `|ρv|`, so the closest admissible state keeps the direction of the momentum.
The 3D projection therefore reduces to the 2D projection (see the 2D method) of
`(ρ, |ρv|, 0, E)`, after which the momentum is rescaled along its direction.
"""
function project_to_admissible_set(cell_average, lower_bounds, variables,
                                   equations::CompressibleEulerEquations3D)
    if state_is_admissible(cell_average, lower_bounds, variables, equations)
        return cell_average
    end
    rho, rho_v1, rho_v2, rho_v3, rho_e_total = cell_average
    momentum = sqrt(rho_v1^2 + rho_v2^2 + rho_v3^2)
    equations_2d = CompressibleEulerEquations2D(equations.gamma)
    u_2d = SVector(rho, momentum, zero(momentum), rho_e_total)
    projected = project_to_admissible_set(u_2d, lower_bounds, variables, equations_2d)
    scale = momentum > 0 ? projected[2] / momentum : zero(momentum)
    return SVector(projected[1], scale * rho_v1, scale * rho_v2, scale * rho_v3,
                   projected[4])
end
end # @muladd
