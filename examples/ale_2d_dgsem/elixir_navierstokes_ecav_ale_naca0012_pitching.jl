# Pure pitching NACA 0012 (no heave), compressible Navier-Stokes, M = 0.2, Re = 1000, with ECAV + LLF + LGL
# DGSEM (N = 3) in ALE form on a deforming O-grid: θ = 30° sin(πt) about x/c = 1/3, ramped in over the first
# period, reduced frequency k = πc/(U Tp) = 1.571, five periods after a precursor at rest of length 3.
# Same setup as the CL1 elixir (case 0); refine with e.g. `cells_per_dimension = (80, 36)`.
# Snapshots (HDF5) every 0.05 and the loads history go to `output_directory`.
# Port of `cl1_2d.py pitch` (Python prototype).
#
# Threads: start Julia with `julia -t 8` (the right-hand side uses `Threads.@threads`).

using OrdinaryDiffEqLowStorageRK
using Trixi

trixi_include(joinpath(@__DIR__, "elixir_navierstokes_ecav_ale_naca0012_cl1.jl");
              case = 0, A0 = 30.0, Tp = 2.0, T0 = 3.0, t_motion = 10.0,
              cells_per_dimension = (40, 18), save_dt = 0.05,
              output_directory = "out_pitching")
