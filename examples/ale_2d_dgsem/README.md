# ECAV on moving (ALE) meshes

Entropy-correction artificial viscosity (ECAV) extended to moving, deforming curvilinear meshes:
collocated LGL DGSEM (weak form) with the local Lax-Friedrichs flux in arbitrary Lagrangian-Eulerian
(ALE) form, for the compressible Euler and Navier-Stokes equations in 2D. Implementation:
`src/semidiscretization/semidiscretization_ale.jl` (`SemidiscretizationALE`, `ALEMesh2D`).

## Method

The unknowns are `(Ju, J)`. `J` is advanced with the discrete geometric conservation law (GCL) by the
same Runge-Kutta method, so a uniform flow is an exact discrete solution on the moving mesh:

    d(Ju)/dt + ∂ξ ĝ¹ + ∂η ĝ² = ECAV (+ Navier-Stokes),   ĝⁱ = Jaⁱ ⋅ (F(u) - u ẋᵀ)
    dJ/dt    = ∂ξ (Ja¹ ⋅ ẋ) + ∂η (Ja² ⋅ ẋ)

The cell entropy residual gains two moving-mesh terms (`φ = ρ`, `ψ = ρ𝐯`, `ν = n ⋅ ẋ`):

    δ_k = -Σ_nodes w (v ⋅ R - φ dJ/dt) - Σ_faces Σ_face nodes w (v ⋅ g* - ψ ⋅ n + ν φ)

and `ε_k = max(0, -δ_k) / Σ w J θ ⋅ Kθ` (θ = BR1 gradient of the entropy variables, `K = ∂u/∂v`). The
viscous operator `∇ ⋅ (ε_k K ∇v)` itself has no mesh-velocity term; at domain boundaries `v* = v` and
the ECAV flux is zero. With `ẋ = 0` the scheme reduces to the static ECAV of Chan (2025). The
semi-discrete entropy budget `dS/dt + B - T = -Σ(δ_k + ε_k D_k) + Σ π_f - NS dissipation` is evaluated
by `ale_diagnostics` and closes to round-off.

## Examples

| elixir | case |
|---|---|
| `elixir_euler_ecav_ale_density_wave.jl` | density wave on a deforming periodic mesh |
| `elixir_navierstokes_ecav_ale_free_stream.jl` | free-stream preservation on the moving CL1 O-grid |
| `elixir_navierstokes_ecav_ale_naca0012_cl1.jl` | HOW5 CL1: heaving/pitching NACA 0012, M = 0.2, Re = 1000 |
| `elixir_navierstokes_ecav_ale_naca0012_pitching.jl` | pure pitching NACA 0012 (30°, k = 1.57), five periods |
| `elixir_euler_ecav_ale_naca0012_pitching.jl` | pitching NACA 0012, Euler, M = 0.5, 3°, k = 0.2 |

## Validation against the Python prototypes

The implementation is a port of the Python prototypes `ecav2d.py` and `cl1_2d.py`:

- density wave (8 × 8, N = 3, T = 0.4): L2(ρ) = 4.010357493036e-3 vs 4.010357493016e-3 (Python), same
  379 steps;
- CL1 case 2, 300 steps from the free stream: wall loads agree to 12 digits, the state to 4e-10
  (max |u| = 50), J to 1e-11;
- free stream on the moving CL1 O-grid: max |u - u∞| = 9e-13 over t ∈ [0.3, 0.6], ECAV stays off;
- entropy budget residual ≤ 1e-13 in all cases.

## Threads and refinement

All loops of the right-hand side use `Threads.@threads :static`; start Julia with `julia -t 8`. (Trixi's
default Polyester backend fails on Apple silicon with "closures are not supported on this platform",
so this solver does not use `@threaded`.) Right-hand side of the CL1 mesh on an Apple M2 Pro:

| elements | 1 thread | 4 threads | 8 threads |
|---|---|---|---|
| 40 × 18 | 3.4 ms | 2.1 ms | 2.5 ms |
| 80 × 36 | 12.2 ms | 3.7 ms | 3.7 ms |
| 160 × 72 | 49.5 ms | 13.7 ms | 12.7 ms |

Refine with `trixi_include(...; cells_per_dimension = (80, 36))`. The explicit time step of the
Navier-Stokes runs is limited by the physical viscosity in the wall elements at the trailing edge
(`Δt ∝ h²`), so halving the wall-normal element size divides the time step by about four.
