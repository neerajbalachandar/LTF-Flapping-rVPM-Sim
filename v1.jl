__authors__ = "NEERAJ BALACHANDAR"
__contact__ = "neerajbalachandar@gmail.com"

using LinearAlgebra
using DelimitedFiles
import FLOWUnsteady as uns
import FLOWVLM as vlm
import FLOWVPM as vpm

# Avoid FLOWVLM colinearity edge-case crash when Gamma is `nothing` in
# geometric-factor evaluations.
vlm.VLMSolver._regularize(true)

# Workaround for FLOWVLM colinearity bug:
# when gamma===nothing, promote_type can become Union{Nothing,Float64}, and
# zeros(::Type{Union{Nothing,Float64}}, 3) throws.
function vlm.VLMSolver._V_AB(A::Vector{<:vlm.VLMSolver.FWrap}, B, C, gamma; ign_col::Bool=false)
    r0 = B - A
    r1 = C - A
    r2 = C - B
    crss = LinearAlgebra.cross(r1, r2)
    magsqr = LinearAlgebra.dot(crss, crss) + (vlm.VLMSolver.regularize ? vlm.VLMSolver.core_rad : 0)

    TF = gamma === nothing ? promote_type(eltype(A), eltype(B), eltype(C)) :
                             promote_type(eltype(A), eltype(B), eltype(C), typeof(gamma))

    if vlm.VLMSolver._check_collinear(magsqr / LinearAlgebra.norm(r0), vlm.VLMSolver.col_crit; ign_col=ign_col)
        if ign_col == false && vlm.VLMSolver.n_col == 1 && vlm.VLMSolver.mute_warning == false
            println("\n\t magsqr:$magsqr \n\t A:$A \n\t B:$B \n\t C:$C")
        end
        return zeros(TF, 3)
    end

    F1 = crss / magsqr
    aux = r1 / sqrt(LinearAlgebra.dot(r1, r1)) - r2 / sqrt(LinearAlgebra.dot(r2, r2))
    F2 = LinearAlgebra.dot(r0, aux)

    if vlm.VLMSolver.blobify
        F1 *= vlm.VLMSolver.gw(LinearAlgebra.norm(crss) / LinearAlgebra.norm(r0), vlm.VLMSolver.smoothing_rad)
    end

    return gamma === nothing ? (F1 * F2) : ((gamma / 4 / pi) * F1 * F2)
end

function vlm.VLMSolver._V_Ainf_out(A::Vector{<:vlm.VLMSolver.FWrap},
                                   infD::Vector{<:vlm.VLMSolver.FWrap}, C, gamma;
                                   ign_col::Bool=false)
    AC = C - A
    unitinfD = infD / sqrt(LinearAlgebra.dot(infD, infD))
    AAp = LinearAlgebra.dot(unitinfD, AC) * unitinfD
    Ap = AAp + A

    boundAAp = vlm.VLMSolver._V_AB(A, Ap, C, gamma; ign_col=ign_col)

    ApC = C - Ap
    crss = LinearAlgebra.cross(infD, ApC)
    mag = sqrt(LinearAlgebra.dot(crss, crss) + (vlm.VLMSolver.regularize ? vlm.VLMSolver.core_rad : 0))

    TF = gamma === nothing ? promote_type(eltype(A), eltype(infD), eltype(C)) :
                             promote_type(eltype(A), eltype(infD), eltype(C), typeof(gamma))

    if vlm.VLMSolver._check_collinear(mag, vlm.VLMSolver.col_crit; ign_col=ign_col)
        return zeros(TF, 3)
    end

    h = mag / sqrt(LinearAlgebra.dot(infD, infD))
    n = crss / mag
    F = n / h

    if vlm.VLMSolver.blobify
        F *= vlm.VLMSolver.gw(h, vlm.VLMSolver.smoothing_rad)
    end

    return gamma === nothing ? (F + boundAAp) : ((gamma / 4 / pi) * F + boundAAp)
end

# =============================================================================
# SIMULATION PARAMETERS
# =============================================================================
AOA             = 60.0
magVinf         = 2.0
rho             = 1.0

# Deformation input (CSV with span/chord grid points per time step)
deformation_csv = joinpath(@__DIR__, "deformation_high_amp_high_freq.csv")
# Expected CSV columns: t, eta_span, eta_chord, dx, dy, dz
# or: t, i_span, i_chord, dx, dy, dz (1-based indices).
# You can also use x,y,z instead of dx,dy,dz; use deformation_mode=:absolute
# if you want absolute positions rather than displacements.
deformation_mode = :displacement
geom_relax       = 1.0     # 0<geom_relax<=1, lower adds damping to motion
disp_scale       = 1.0     # scale factor applied to CSV displacements
max_abs_disp_factor = 0.01 # clamp displacement to factor*span

# Chordwise discretization (rows along the chord)
n_chord         = 8
eta_chord_edges = collect(range(0.0, 1.0; length=n_chord+1))

# Time parameters
nsteps          = 400

# VPM parameters
p_per_step      = 1
lambda_vpm      = 2.0
unsteady_shedcrit = 0.0
vlm_rlx          = 0.35
shed_starting    = true

# Freestream
Vinf(X, t) = magVinf*[cosd(AOA), 0.0, sind(AOA)]

# =============================================================================
# GEOMETRY AND CHORDWISE DISCRETIZATION
# =============================================================================

function chord_length_twist(xl, zl, xt, zt)
    dx = xt - xl
    dz = zt - zl
    c = sqrt(dx*dx + dz*dz)
    twist = atan(-dz, dx) * 180 / pi
    return c, twist
end

function split_wing_chordwise(wing_base, eta_edges::Vector{Float64})
    nrows = length(eta_edges) - 1
    rows = Vector{typeof(wing_base)}(undef, nrows)
    refs = Vector{typeof(wing_base)}(undef, nrows)

    m = vlm.get_m(wing_base)
    nch = length(wing_base._xlwingdcr)
    @assert nch == m + 1

    for j in 1:nrows
        eta0 = eta_edges[j]
        eta1 = eta_edges[j+1]

        xl1 = wing_base._xlwingdcr[1]
        yl1 = wing_base._ywingdcr[1]
        zl1 = wing_base._zlwingdcr[1]
        xt1 = wing_base._xtwingdcr[1]
        zt1 = wing_base._ztwingdcr[1]
        xle1 = xl1 + eta0 * (xt1 - xl1)
        zle1 = zl1 + eta0 * (zt1 - zl1)
        xte1 = xl1 + eta1 * (xt1 - xl1)
        zte1 = zl1 + eta1 * (zt1 - zl1)
        c1, t1 = chord_length_twist(xle1, zle1, xte1, zte1)
        w = vlm.Wing(xle1, yl1, zle1, c1, t1)

        for i in 2:nch
            xl = wing_base._xlwingdcr[i]
            yl = wing_base._ywingdcr[i]
            zl = wing_base._zlwingdcr[i]
            xt = wing_base._xtwingdcr[i]
            zt = wing_base._ztwingdcr[i]
            xle = xl + eta0 * (xt - xl)
            zle = zl + eta0 * (zt - zl)
            xte = xl + eta1 * (xt - xl)
            zte = zl + eta1 * (zt - zl)
            c, t = chord_length_twist(xle, zle, xte, zte)
            vlm.addchord(w, xle, yl, zle, c, t, 1; r=1.0)
        end

        @assert vlm.get_m(w) == m
        rows[j] = w
        refs[j] = deepcopy(w)
    end

    return rows, refs
end

function span_extent(wings)
    ys = Float64[]
    for w in wings
        append!(ys, w._ywingdcr)
    end
    return maximum(ys) - minimum(ys)
end

uniform_eta(n::Int) = n <= 1 ? [0.0] : collect(range(0.0, 1.0; length=n))

function interp_profile(eta_src::Vector{Float64}, vals::Matrix{Float64}, eta::Float64)
    n = length(eta_src)
    if n == 1
        return copy(vals[1, :])
    end
    e = clamp(eta, eta_src[1], eta_src[end])
    j = searchsortedlast(eta_src, e)
    if j <= 0
        return copy(vals[1, :])
    elseif j >= n
        return copy(vals[end, :])
    else
        e0 = eta_src[j]
        e1 = eta_src[j+1]
        w = (e - e0) / max(e1 - e0, eps(Float64))
        return (1-w).*vals[j, :] .+ w.*vals[j+1, :]
    end
end

function sample_grid_disp(grid::Array{Float64,3}, eta_span_src::Vector{Float64},
                          eta_chord_src::Vector{Float64},
                          eta_span::Float64, eta_chord::Float64)
    ns = size(grid, 1)
    tmp = zeros(Float64, ns, 3)
    for i in 1:ns
        vals = reshape(grid[i, :, :], length(eta_chord_src), 3)
        tmp[i, :] .= interp_profile(eta_chord_src, vals, eta_chord)
    end
    return interp_profile(eta_span_src, tmp, eta_span)
end

function sample_chordwise_fields(u_grid::Array{Float64,3},
                                 eta_src::Vector{Float64},
                                 eta_queries::Vector{Float64})
    m = size(u_grid, 1)
    nq = length(eta_queries)
    out = zeros(Float64, m, nq, 3)
    for i in 1:m
        vals = reshape(u_grid[i, :, :], length(eta_src), 3)
        for j in 1:nq
            out[i, j, :] .= interp_profile(eta_src, vals, eta_queries[j])
        end
    end
    return out
end

function eta_span_from_wing(wing_ref)
    ys = abs.(wing_ref._ym)
    ymin = minimum(ys)
    ymax = maximum(ys)
    denom = max(ymax - ymin, eps(Float64))
    return [(ys[i] - ymin) / denom for i in eachindex(ys)]
end

function update_geometry_absolute(wing, wing_ref, u_cp, u_vortex, u_le, u_te)
    m = vlm.get_m(wing)
    @assert size(u_cp,1) == m
    @assert size(u_vortex,1) == m
    @assert size(u_le,1) == m
    @assert size(u_te,1) == m

    # Control points
    for i in 1:m
        wing._xm[i] = wing_ref._xm[i] + u_cp[i,1]
        wing._ym[i] = wing_ref._ym[i] + u_cp[i,2]
        wing._zm[i] = wing_ref._zm[i] + u_cp[i,3]
    end

    # Bound vortices
    for i in 1:(m+1)
        idx = min(i, m)
        wing._xn[i] = wing_ref._xn[i] + u_vortex[idx,1]
        wing._yn[i] = wing_ref._yn[i] + u_vortex[idx,2]
        wing._zn[i] = wing_ref._zn[i] + u_vortex[idx,3]
    end

    # Leading & trailing edges
    nch = length(wing._xlwingdcr)
    for i in 1:nch
        idx = min(i, m)
        wing._xlwingdcr[i] = wing_ref._xlwingdcr[i] + u_le[idx,1]
        wing._zlwingdcr[i] = wing_ref._zlwingdcr[i] + u_le[idx,3]
        wing._xtwingdcr[i] = wing_ref._xtwingdcr[i] + u_te[idx,1]
        wing._ztwingdcr[i] = wing_ref._ztwingdcr[i] + u_te[idx,3]
        wing._ywingdcr[i]  = wing_ref._ywingdcr[i]  + 0.5*(u_le[idx,2] + u_te[idx,2])
    end

    # Force horseshoes to rebuild with the updated geometry on the next step.
    wing._HSs = nothing
end

struct DeformationData
    times::Vector{Float64}
    eta_span::Vector{Float64}
    eta_chord::Vector{Float64}
    grids::Vector{Array{Float64,3}}
end

function read_deformation_csv(path::String)
    data, header = readdlm(path, ',', header=true)
    hdr = [lowercase(strip(String(h))) for h in header]
    col = Dict(hdr[i] => i for i in 1:length(hdr))

    function pickcol(names...)
        for n in names
            if haskey(col, n)
                return col[n]
            end
        end
        return nothing
    end

    idx_t = pickcol("t", "time")
    idx_eta_span = pickcol("eta_span", "eta_s", "span", "s")
    idx_eta_chord = pickcol("eta_chord", "eta_c", "chord", "c")
    idx_i_span = pickcol("i_span", "span_i", "ispan")
    idx_i_chord = pickcol("i_chord", "chord_i", "ichord")
    idx_dx = pickcol("dx", "ux", "disp_x", "x", "pos_x")
    idx_dy = pickcol("dy", "uy", "disp_y", "y", "pos_y")
    idx_dz = pickcol("dz", "uz", "disp_z", "z", "pos_z")

    idx_dx === nothing && error("CSV missing displacement columns (dx,dy,dz or ux,uy,uz).")
    idx_dy === nothing && error("CSV missing displacement columns (dx,dy,dz or ux,uy,uz).")
    idx_dz === nothing && error("CSV missing displacement columns (dx,dy,dz or ux,uy,uz).")

    tvals = idx_t === nothing ? fill(0.0, size(data,1)) : Float64.(data[:, idx_t])
    times = sort(unique(tvals))
    time_key = Dict{Float64, Int}()
    for (i, t) in enumerate(times)
        time_key[round(t, digits=6)] = i
    end

    # Determine span/chord indexing
    if idx_i_span !== nothing && idx_i_chord !== nothing
        i_span_vals = Int.(data[:, idx_i_span])
        i_chord_vals = Int.(data[:, idx_i_chord])
        n_span = maximum(i_span_vals)
        n_chord = maximum(i_chord_vals)
        eta_span = uniform_eta(n_span)
        eta_chord = uniform_eta(n_chord)

        grids = [zeros(Float64, n_span, n_chord, 3) for _ in times]
        for r in 1:size(data,1)
            ti = time_key[round(tvals[r], digits=6)]
            i = i_span_vals[r]
            j = i_chord_vals[r]
            grids[ti][i, j, 1] = Float64(data[r, idx_dx])
            grids[ti][i, j, 2] = Float64(data[r, idx_dy])
            grids[ti][i, j, 3] = Float64(data[r, idx_dz])
        end
        return DeformationData(times, eta_span, eta_chord, grids)
    end

    if idx_eta_span === nothing || idx_eta_chord === nothing
        error("CSV must include (eta_span, eta_chord) or (i_span, i_chord) columns.")
    end

    eta_span_vals = Float64.(data[:, idx_eta_span])
    eta_chord_vals = Float64.(data[:, idx_eta_chord])
    eta_span = sort(unique(eta_span_vals))
    eta_chord = sort(unique(eta_chord_vals))

    span_key = Dict{Float64, Int}()
    chord_key = Dict{Float64, Int}()
    for (i, e) in enumerate(eta_span)
        span_key[round(e, digits=6)] = i
    end
    for (i, e) in enumerate(eta_chord)
        chord_key[round(e, digits=6)] = i
    end

    grids = [zeros(Float64, length(eta_span), length(eta_chord), 3) for _ in times]
    for r in 1:size(data,1)
        ti = time_key[round(tvals[r], digits=6)]
        i = span_key[round(eta_span_vals[r], digits=6)]
        j = chord_key[round(eta_chord_vals[r], digits=6)]
        grids[ti][i, j, 1] = Float64(data[r, idx_dx])
        grids[ti][i, j, 2] = Float64(data[r, idx_dy])
        grids[ti][i, j, 3] = Float64(data[r, idx_dz])
    end

    return DeformationData(times, eta_span, eta_chord, grids)
end

function deformation_at_time(data::DeformationData, t::Float64)
    if length(data.times) == 1
        return data.grids[1]
    end
    if t <= data.times[1]
        return data.grids[1]
    elseif t >= data.times[end]
        return data.grids[end]
    end
    idx = searchsortedlast(data.times, t)
    t0 = data.times[idx]
    t1 = data.times[idx+1]
    w = (t - t0) / max(t1 - t0, eps(Float64))
    return (1-w) .* data.grids[idx] .+ w .* data.grids[idx+1]
end

function map_deformation_to_grid(grid_src::Array{Float64,3},
                                 eta_span_src::Vector{Float64},
                                 eta_chord_src::Vector{Float64},
                                 eta_span_dst::Vector{Float64},
                                 eta_chord_dst::Vector{Float64})
    m = length(eta_span_dst)
    nc = length(eta_chord_dst)
    out = zeros(Float64, m, nc, 3)
    for i in 1:m
        for j in 1:nc
            out[i, j, :] .= sample_grid_disp(grid_src, eta_span_src, eta_chord_src,
                                             eta_span_dst[i], eta_chord_dst[j])
        end
    end
    return out
end

println("Initializing geometry...")
components = uns.read_degengeom(joinpath(@__DIR__, "Wing_DegenGeom.csv"))
wing_idx = findfirst(c -> c.name == "Wing", components)
wing_idx === nothing && error("Wing component not found in Wing_DegenGeom.csv")
wing_component = components[wing_idx]

wing_left = uns.import_vsp(wing_component; geomType="wing")
wing_right = uns.import_vsp(wing_component; geomType="wing", flip_y=true)

left_rows, left_refs = split_wing_chordwise(wing_left, eta_chord_edges)
right_rows, right_refs = split_wing_chordwise(wing_right, eta_chord_edges)

system = vlm.WingSystem()
for j in 1:n_chord
    vlm.addwing(system, "WingL_Row$(j)", left_rows[j])
end
for j in 1:n_chord
    vlm.addwing(system, "WingR_Row$(j)", right_rows[j])
end

vehicle = uns.VLMVehicle(system;
                         vlm_system=system,
                         wake_system=system)

all_rows = vcat(left_rows, right_rows)
span = span_extent(all_rows)
max_abs_disp = max_abs_disp_factor * span

m_span = vlm.get_m(left_refs[1])

eta_chord_cp = [eta_chord_edges[j] + 0.75*(eta_chord_edges[j+1]-eta_chord_edges[j]) for j in 1:n_chord]
eta_chord_comm = copy(eta_chord_cp)
eta_chord_vortex = [eta_chord_edges[j] + 0.25*(eta_chord_edges[j+1]-eta_chord_edges[j]) for j in 1:n_chord]
eta_chord_le = [eta_chord_edges[j] for j in 1:n_chord]
eta_chord_te = [eta_chord_edges[j+1] for j in 1:n_chord]

eta_span_left = eta_span_from_wing(left_refs[1])
eta_span_right = eta_span_from_wing(right_refs[1])

u_prev_left = zeros(Float64, length(eta_span_left), n_chord, 3)
u_prev_right = zeros(Float64, length(eta_span_right), n_chord, 3)

ref_cp_left = zeros(Float64, m_span, n_chord, 3)
ref_cp_right = zeros(Float64, m_span, n_chord, 3)
for j in 1:n_chord
    for i in 1:m_span
        ref_cp_left[i, j, 1] = left_refs[j]._xm[i]
        ref_cp_left[i, j, 2] = left_refs[j]._ym[i]
        ref_cp_left[i, j, 3] = left_refs[j]._zm[i]
        ref_cp_right[i, j, 1] = right_refs[j]._xm[i]
        ref_cp_right[i, j, 2] = right_refs[j]._ym[i]
        ref_cp_right[i, j, 3] = right_refs[j]._zm[i]
    end
end

deformation_data = isfile(deformation_csv) ? read_deformation_csv(deformation_csv) : nothing
if deformation_data === nothing
    println("Deformation CSV not found; running with rigid geometry.")
else
    println("Loaded deformation CSV: $deformation_csv")
end

# Wake length based on span
wakelength = 2.75 * span

     = wakelength / magVinf
nsteps = Int(nsteps)
dt = ttot / nsteps

sigma_vpm_overwrite = lambda_vpm * magVinf * dt / p_per_step
sigma_vlm_solver = -1
sigma_vlm_surf   = 0.05 * span

# =============================================================================
# SIMULATION SETUP
# =============================================================================

Vvehicle(t) = zeros(3)
anglevehicle(t) = zeros(3)

maneuver = uns.KinematicManeuver((), (), Vvehicle, anglevehicle)

Vref = 0.0
RPMref = 0.0
Vinit = zeros(3)
Winit = zeros(3)

simulation = uns.Simulation(vehicle, maneuver, Vref, RPMref, ttot;
                              Vinit=Vinit, Winit=Winit)

save_path = normpath(joinpath(@__DIR__, "results"))
run_name = "flapping"
mkpath(save_path)

max_particles = Int((nsteps+1) * (vlm.get_m(vehicle.vlm_system) * (p_per_step+1) + p_per_step))

# Only the trailing-edge chordwise row sheds wake particles.
omit_shedding = Int[]
for base in (0, n_chord)
    for j in 1:(n_chord-1)
        push!(omit_shedding, base + j)
    end
end

# Wake treatment adapted from FLOWUnsteady examples
rmv_strength = 2 * 2 / p_per_step * dt / (1 / 12)
minmaxGamma = rmv_strength .* [0.0001, 0.15]
wake_treatment_strength = uns.remove_particles_strength(
    minmaxGamma[1]^2, minmaxGamma[2]^2; every_nsteps=5
)

minmaxsigma = sigma_vpm_overwrite .* [0.1, 6.0]
wake_treatment_sigma = uns.remove_particles_sigma(
    minmaxsigma[1], minmaxsigma[2]; every_nsteps=5
)

wake_treatment_sphere = uns.remove_particles_sphere(
    (3.0 * span)^2, 1; Xoff=[0.5 * span, 0.0, 0.0]
)

wake_treatment = uns.concatenate(
    wake_treatment_sphere,
    wake_treatment_strength,
    wake_treatment_sigma
)

# Robust FMM setup for long runs
vpm_fmm_settings = vpm.FMM(
    p=4,
    ncrit=50,
    theta=0.4,
    shrink_recenter=true,
    relative_tolerance=1e-3,
    absolute_tolerance=1e-3,
    autotune_p=true,
    autotune_ncrit=true,
    autotune_reg_error=false,
    default_rho_over_sigma=1.0,
    min_ncrit=3
)

function deformation_runtime_function(sim, pfield, t, dt; vprintln=(s)->nothing)
    if deformation_data === nothing
        return false
    end

    grid_src = deformation_at_time(deformation_data, t)

    u_left = map_deformation_to_grid(grid_src, deformation_data.eta_span, deformation_data.eta_chord,
                                     eta_span_left, eta_chord_comm)
    u_right = map_deformation_to_grid(grid_src, deformation_data.eta_span, deformation_data.eta_chord,
                                      eta_span_right, eta_chord_comm)

    if deformation_mode == :absolute
        u_left .-= ref_cp_left
        u_right .-= ref_cp_right
    elseif deformation_mode != :displacement
        error("Invalid deformation_mode: $(deformation_mode). Use :displacement or :absolute.")
    end

    u_left .*= disp_scale
    u_right .*= disp_scale

    u_left .= clamp.(u_left, -max_abs_disp, max_abs_disp)
    u_right .= clamp.(u_right, -max_abs_disp, max_abs_disp)

    u_left .= geom_relax .* u_left .+ (1 - geom_relax) .* u_prev_left
    u_right .= geom_relax .* u_right .+ (1 - geom_relax) .* u_prev_right
    u_prev_left .= u_left
    u_prev_right .= u_right

    u_vortex_left = sample_chordwise_fields(u_left, eta_chord_comm, eta_chord_vortex)
    u_le_left = sample_chordwise_fields(u_left, eta_chord_comm, eta_chord_le)
    u_te_left = sample_chordwise_fields(u_left, eta_chord_comm, eta_chord_te)

    u_vortex_right = sample_chordwise_fields(u_right, eta_chord_comm, eta_chord_vortex)
    u_le_right = sample_chordwise_fields(u_right, eta_chord_comm, eta_chord_le)
    u_te_right = sample_chordwise_fields(u_right, eta_chord_comm, eta_chord_te)

    for j in 1:n_chord
        update_geometry_absolute(
            left_rows[j], left_refs[j],
            u_left[:, j, :], u_vortex_left[:, j, :], u_le_left[:, j, :], u_te_left[:, j, :]
        )
    end

    for j in 1:n_chord
        update_geometry_absolute(
            right_rows[j], right_refs[j],
            u_right[:, j, :], u_vortex_right[:, j, :], u_le_right[:, j, :], u_te_right[:, j, :]
        )
    end

    return false
end

runtime_pipeline = uns.concatenate(wake_treatment, deformation_runtime_function)

# =============================================================================
# RUN SIMULATION
# =============================================================================

uns.run_simulation(simulation, nsteps;
    Vinf=Vinf,
    rho=rho,
    p_per_step=Int(p_per_step),
    max_particles=Int(max_particles),
    sigma_vlm_solver=sigma_vlm_solver,
    sigma_vlm_surf=sigma_vlm_surf,
    sigma_rotor_surf=sigma_vlm_surf,
    sigma_vpm_overwrite=sigma_vpm_overwrite,
    vpm_fmm=vpm_fmm_settings,
    shed_starting=shed_starting,
    shed_unsteady=true,
    unsteady_shedcrit=unsteady_shedcrit,
    omit_shedding=omit_shedding,
    wake_coupled=true,
    vlm_rlx=vlm_rlx,
    extra_runtime_function=runtime_pipeline,
    save_path=save_path,
    run_name=run_name,
    create_savepath=false,
    prompt=false,
    nsteps_save=5,
    save_horseshoes=true
)

println("Fluid solver finished.")
println("Fluid outputs saved in: $save_path")
