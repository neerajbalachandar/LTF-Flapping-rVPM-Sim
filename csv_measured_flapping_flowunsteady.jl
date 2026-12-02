# =============================================================================
# FLOWUnsteady: flapping wing driven by measured high-speed-camera CSV frames
# =============================================================================
# One-file implementation.  No sinusoidal flapping law is used.
#
# INPUT CSV FORMAT: VIC-3D stereo-DIC export, one file per camera frame
#   X, Y, Z : REFERENCE (undeformed) coordinates of each DIC subset [mm].
#             These are identical in every frame -- they do NOT move.
#   U, V, W : displacement of that subset from the reference [mm].
#   CURRENT position in a frame = (X+U, Y+V, Z+W).   <-- used by this script
#   sigma   : VIC match confidence [px]; sigma < 0 -> subset not correlated
#   x, y    : subset centre in the reference image [px]; same grid every frame,
#             so row i is the SAME material point in every CSV.
#
# Kinematics are tracked in a Lagrangian way: span strips and their LE/TE point
# bands are chosen once on the reference shape, then the current positions of
# those same material points are read in every frame. The VLM lattice therefore
# follows the measured flapping, bending and twist without stations sliding
# along the span as the wing folds. FLOWUnsteady differentiates the moving
# lattice between frames to get the surface kinematic velocity.
#
# Coordinate convention inferred from the supplied sample:
#   CSV X -> FLOWVLM spanwise y
#   CSV Y -> FLOWVLM chordwise x (with sign reversal: leading edge -> -x)
#   CSV Z -> FLOWVLM z
#   COORD_SCALE = 1e-3 assumes the CSV coordinates are in millimetres.
#
# MODEL LIMITATION:
#   FLOWVLM's standard vlm.Wing is a spanwise horseshoe/lifting-line model.
#   This script extracts measured leading- and trailing-edge coordinates at
#   every span station and updates them from every CSV frame. It therefore
#   captures measured spanwise bending, heave, and twist from the edge motion.
#   Between the two edges, FLOWVLM represents each spanwise strip by a straight
#   chord line. Arbitrary chordwise camber/curvature in the point cloud is not
#   represented exactly by the standard Wing class; that would require a
#   custom multi-chordwise surface/VLM implementation.
#
#   A vlm.Wing places each chord at a fixed spanwise y of its own frame, so a
#   single wing cannot represent large flapping (stations pile up as the outer
#   wing approaches vertical). The wing is therefore split at the root into a
#   left and a right vlm.Wing that share the root chord. Each half's frame is
#   re-fitted every frame (x along the root chord, y along that half's mean
#   span line), so only the bending RELATIVE to that line has to stay below
#   ~90 deg. The two root trailing vortices coincide and net to the circulation
#   difference, as for a continuous wing.
#
# The custom geometry update is called through the KinematicManeuver angle
# callback. FLOWUnsteady calls this callback before its VLM solve at every
# simulation step. The callback changes the Wing's geometry arrays and returns
# zero rigid-body angles. FLOWUnsteady then computes the mesh kinematic velocity
# from the current and previous VLM control-point locations.
# =============================================================================

using FLOWUnsteady
import FLOWUnsteady as uns
import FLOWUnsteady: vlm, vpm, gt
using CSV
using Statistics
using LinearAlgebra
using Printf

# FLOWVLM versions that calculate `zeros(promote_type(..., typeof(nothing)), 3)`
# fail when a control point is collinear with a vortex segment. This occurs
# during influence-matrix assembly, where `gamma` is intentionally `nothing`.
# Replace that method at load time so this also works in an already-running
# Julia session that has cached the older package implementation.
@eval vlm.VLMSolver begin
    function _V_AB(A::Vector{<:FWrap}, B, C, gamma; ign_col::Bool=false)
        r0 = B - A
        r1 = C - A
        r2 = C - B
        crss = cross(r1, r2)
        magsqr = dot(crss, crss) + (regularize ? core_rad : 0)

        TF = isnothing(gamma) ? promote_type(eltype(A), eltype(B), eltype(C)) :
                                promote_type(eltype(A), eltype(B), eltype(C), typeof(gamma))

        if _check_collinear(magsqr / norm(r0), col_crit; ign_col=ign_col)
            if ign_col == false && n_col == 1 && mute_warning == false
                println("\n\t magsqr:$magsqr \n\t A:$A \n\t B:$B \n\t C:$C")
            end
            return zeros(TF, 3)
        end

        F1 = crss / magsqr
        aux = r1 / sqrt(dot(r1, r1)) - r2 / sqrt(dot(r2, r2))
        F2 = dot(r0, aux)
        blobify && (F1 *= gw(norm(crss) / norm(r0), smoothing_rad))

        return isnothing(gamma) ? F1 * F2 : (gamma / 4 / pi) * F1 * F2
    end
end

# =============================================================================
# USER SETTINGS -- EDIT THESE PATHS/VALUES
# =============================================================================

# Folder containing frame_000001_0.csv ... frame_003435_0.csv.
# Resolve relative to this script, not the current Julia working directory.
const FRAME_DIR = normpath(joinpath(@__DIR__, "expt_data_highspeedcam"))

# Filename convention demonstrated by the uploaded sample: frame_000027_0.csv
const FRAME_REGEX = r"^frame_(\d+)_0\.csv$"
const FIRST_FRAME_ID = 1
const LAST_FRAME_ID  = 3435

# IMPORTANT: replace with the actual high-speed-camera acquisition FPS.
# This value determines the physical simulation time and all derived velocities.
const CAMERA_FPS = 1000.0

# Use every Nth frame (1 = every frame). dt = FRAME_STRIDE / CAMERA_FPS.
const FRAME_STRIDE = 1

# ---- Simulate only the beginning of the record (the motion is periodic) ----
# Fraction of the CSV record, counted from FIRST_FRAME_ID, that is loaded and
# simulated. Only these frames are read from disk.
const SIM_FRACTION = 0.35
# Absolute override: simulate this many frames instead (nothing = use SIM_FRACTION).
const SIM_MAX_FRAMES = nothing
# Estimate the flapping period from the wing-tip height (autocorrelation) and
# shorten the run to a whole number of flapping cycles.
const TRIM_TO_WHOLE_CYCLES = true

# Rotate the measured data about Z so the tip-to-tip axis of the reference
# planform lies along CSV X. The VIC-3D export has the span ~9 deg off X.
const ALIGN_SPAN_AXIS = true

# Span position of the wing root / body centreline [mm, CSV units after
# alignment]. The wing is split here into left and right half-wings, each with
# its own coordinate frame that follows that half's flapping.
const ROOT_SPAN_POSITION = 0.0

# Gap filling for DIC dropouts (e.g. wingtip lost at the top of the stroke):
# minimum points in each station's local fit, and the span distance [mm] above
# which a bridged gap is listed in the quality report (does not stop the run).
const FIT_MIN_POINTS = 12
const MAX_FILL_REACH_MM = 60.0

# Minimum spacing between neighbouring stations in a half-wing's own frame
# (fraction of the nominal spacing). Out-of-order stations are corrected by the
# smallest amount needed; frames needing more than REPORT_ORDER_FIX_MM are
# listed in the quality report (they do NOT stop the run).
const MIN_STATION_GAP_FRACTION = 0.25
const REPORT_ORDER_FIX_MM = 5.0

# Temporal de-spiking of station positions: running-median window [frames] and
# the deviation [mm] above which a station is treated as a one-frame glitch.
const DESPIKE_WINDOW = 5
const DESPIKE_MM = 3.0

# A subset is part of the tracked wing if it is valid in at least this
# fraction of the loaded frames.
const MATERIAL_VALID_FRACTION = 0.5

# Write the extracted LE/TE curves of every frame to a CSV for checking.
const SAVE_EDGE_DIAGNOSTICS = true

# Coordinate calibration. The supplied sample is approximately 330 mm span,
# so millimetres -> metres is a reasonable initial assumption.
const COORD_SCALE = 1.0e-3
const SPAN_SIGN    =  1.0   # FLOWVLM +y = +CSV X
const CHORD_SIGN   = -1.0   # FLOWVLM +x = -CSV Y (LE at CSV Y max)
const Z_SIGN       =  1.0   # FLOWVLM +z = +CSV Z

# Spanwise VLM resolution. 100 stations means 99 spanwise horseshoe panels.
const N_SPAN_STATIONS = 100
const EDGE_QUANTILE   = 0.05
const MIN_POINTS_PER_STATION = 5    # error if a span strip has fewer reference points
const SAVE_EVERY_N_STEPS = 1

# Freestream and fluid properties
const U_INF       = 2.0       # m/s
const AOA_DEG     = 0.0       # angle of inflow relative to +FLOWVLM x, degrees
const RHO         = 1.200     # kg/m^3
const MU          = 1.82e-5   # Pa s

# VLM/VPM settings
const P_PER_STEP          = 2
const SHED_STARTING       = true
const SHED_UNSTEADY       = true
const UNSTEADY_SHEDCRIT   = 0.001
const WAKE_COUPLED        = true
const VLM_RLX             = 0.5
const VLM_VORTEX_SHEET    = false
const VPM_INTEGRATION     = vpm.euler
const VPM_VISCOUS         = vpm.Inviscid()
const VPM_SFS             = vpm.SFS_none
const SIGMA_VLM_SOLVER    = 0.002
const SIGMA_FACTOR_VPM_ON_VLM = 3.0
const MAX_PARTICLES       = 3_000_000

# Output
const RUN_NAME  = "measured_csv_flapping"
const SAVE_PATH = joinpath(@__DIR__, "Results_CSV_Flapping")

# Optional Eulerian velocity/vorticity-field reconstruction from the saved VPM
# particles. Leave false for the first run; the VPM wake VTKs are already saved.
const COMPUTE_FLUID_DOMAIN = false
const FDOM_EVERY_N_STEPS = 10

# =============================================================================
# CSV READING AND WING-SURFACE REDUCTION
# =============================================================================

"""
Return a named numeric CSV column, allowing whitespace/quotes around header names.
Matching is case-sensitive first, because VIC-3D uses both `X` (mm) and `x` (px).
"""
function csv_numeric_column(table, requested_name::AbstractString, filepath::AbstractString)
    names = collect(propertynames(table))
    clean(n) = strip(replace(string(n), "\"" => ""))
    idx = findfirst(n -> clean(n) == requested_name, names)
    idx === nothing && (idx = findfirst(n -> lowercase(clean(n)) == lowercase(requested_name), names))
    idx === nothing && error("CSV '$filepath' is missing required column '$requested_name'. " *
                              "Found columns: $(join(string.(names), ", "))")
    return Float64.(getproperty(table, names[idx]))
end

"Read one VIC-3D CSV frame: reference coordinates, displacements, validity, pixel grid."
function read_dic_frame(filepath::AbstractString)
    table = CSV.File(filepath; stripwhitespace=true)
    col(name) = csv_numeric_column(table, name, filepath)
    X, Y, Z = col("X"), col("Y"), col("Z")
    U, V, W = col("U"), col("V"), col("W")
    sigma   = col("sigma")
    px, py  = col("x"), col("y")
    valid = (sigma .> 0.0) .& isfinite.(X) .& isfinite.(Y) .& isfinite.(Z) .&
            isfinite.(U) .& isfinite.(V) .& isfinite.(W)
    return (X=X, Y=Y, Z=Z, U=U, V=V, W=W, valid=valid, px=px, py=py)
end

"""
Rows whose reference XYZ is VIC-3D's constant fill value for subsets outside the
wing (the same triple repeated thousands of times, e.g. 159.174,-941.569,2210.54).
"""
function fill_value_rows(fr)
    counts = Dict{NTuple{3,Float64},Int}()
    for i in eachindex(fr.X)
        key = (fr.X[i], fr.Y[i], fr.Z[i])
        counts[key] = get(counts, key, 0) + 1
    end
    fills = Set(k for (k, c) in counts if c > 50)
    return [(fr.X[i], fr.Y[i], fr.Z[i]) in fills for i in eachindex(fr.X)]
end

"Centred running median with window `w` (shrinks at the ends)."
function running_median(v::AbstractVector{Float64}, w::Int)
    nv = length(v); h = w ÷ 2
    return [median(view(v, max(1, i - h):min(nv, i + h))) for i in 1:nv]
end

"""
Weighted least-squares fit z of y subject to z[i+1] - z[i] >= gap
(pool-adjacent-violators on y - gap*i). A large weight pins a value.
"""
function pav_min_gap(y::Vector{Float64}, w::Vector{Float64}, gap::Float64)
    n = length(y)
    yp = y .- gap .* (0:n-1)
    mval = Float64[]; wsum = Float64[]; cnt = Int[]
    for i in 1:n
        push!(mval, yp[i]); push!(wsum, w[i]); push!(cnt, 1)
        while length(mval) > 1 && mval[end-1] > mval[end]
            m2, w2, c2 = pop!(mval), pop!(wsum), pop!(cnt)
            m1, w1, c1 = pop!(mval), pop!(wsum), pop!(cnt)
            push!(mval, (m1 * w1 + m2 * w2) / (w1 + w2)); push!(wsum, w1 + w2); push!(cnt, c1 + c2)
        end
    end
    z = reduce(vcat, [fill(mval[b], cnt[b]) for b in eachindex(mval)])
    return z .+ gap .* (0:n-1)
end

"""
Load every frame and reduce it to LE/TE curves of a fixed set of material strips.

1. Reference shape = X,Y,Z (identical in all frames; verified below).
2. Current shape of frame k = X+U, Y+V, Z+W.
3. Span strips and their LE/TE point bands are chosen ONCE on the reference
   shape; every frame then uses the current positions of those same points.
"""
function load_measured_kinematics(frame_files::Vector{String}, frame_ids::Vector{Int}; dt::Float64)
    nf = length(frame_files)
    ref = read_dic_frame(frame_files[1])
    npts = length(ref.X)

    cand = findall(.!fill_value_rows(ref) .& isfinite.(ref.X) .& isfinite.(ref.Y) .& isfinite.(ref.Z))
    nc = length(cand)
    nc >= 100 || error("Only $nc candidate wing subsets found in $(frame_files[1]).")

    # Current coordinates of every candidate subset in every frame (raw CSV axes, mm).
    cx = Matrix{Float32}(undef, nc, nf)
    cy = similar(cx)
    cz = similar(cx)
    valid = falses(nc, nf)

    for k in 1:nf
        fr = k == 1 ? ref : read_dic_frame(frame_files[k])
        length(fr.X) == npts || error("Frame $(frame_ids[k]) has $(length(fr.X)) rows; expected $npts.")
        (fr.px == ref.px && fr.py == ref.py) || error(
            "Frame $(frame_ids[k]) uses a different DIC subset grid; rows are not the same material points.")

        v = fr.valid[cand]
        both = v .& ref.valid[cand]
        if any(both)
            dref = maximum(max.(abs.(fr.X[cand][both] .- ref.X[cand][both]),
                                abs.(fr.Y[cand][both] .- ref.Y[cand][both]),
                                abs.(fr.Z[cand][both] .- ref.Z[cand][both])))
            dref < 1.0e-6 || error(
                "X,Y,Z differ between frames $(frame_ids[1]) and $(frame_ids[k]) (max $(dref) mm). " *
                "This script expects VIC-3D's convention: X,Y,Z = reference, U,V,W = displacement. " *
                "If your export already contains current coordinates, do not add U,V,W.")
        end

        valid[:, k] .= v
        cx[:, k] .= Float32.(fr.X[cand] .+ fr.U[cand])
        cy[:, k] .= Float32.(fr.Y[cand] .+ fr.V[cand])
        cz[:, k] .= Float32.(fr.Z[cand] .+ fr.W[cand])

        if k == 1 || k % 100 == 0 || k == nf
            @printf("  Read frame %d (%d / %d): %d valid wing subsets\n", frame_ids[k], k, nf, count(v))
        end
    end

    # Material point set: subsets that are valid in most frames.
    frac = vec(sum(valid; dims=2)) ./ nf
    mat = findall(frac .>= MATERIAL_VALID_FRACTION)
    length(mat) >= 100 || error("Only $(length(mat)) subsets are valid in >= $(MATERIAL_VALID_FRACTION) of frames.")
    Xr, Yr, Zr = ref.X[cand[mat]], ref.Y[cand[mat]], ref.Z[cand[mat]]
    cx, cy, cz, valid = cx[mat, :], cy[mat, :], cz[mat, :], valid[mat, :]

    # Optional in-plane alignment: principal axis of the reference planform -> X.
    theta = 0.0
    if ALIGN_SPAN_AXIS
        A = hcat(Xr .- mean(Xr), Yr .- mean(Yr))
        E = eigen(Symmetric(A' * A))
        v1 = E.vectors[:, argmax(E.values)]
        v1[1] < 0 && (v1 = -v1)
        theta = atan(v1[2], v1[1])
    end
    ct, st = cos(theta), sin(theta)
    to_vlm(X, Y, Z) = (SPAN_SIGN  .* COORD_SCALE .* ( ct .* X .+ st .* Y),   # span  (y)
                       CHORD_SIGN .* COORD_SCALE .* (-st .* X .+ ct .* Y),   # chord (x)
                       Z_SIGN     .* COORD_SCALE .* Z)                       # z

    # Strips on the reference shape (material coordinates).
    sref, cref, _ = to_vlm(Xr, Yr, Zr)
    smin, smax = extrema(sref)
    inset = 0.005 * (smax - smin)
    stations = collect(range(smin + inset, smax - inset; length=N_SPAN_STATIONS))
    ds = stations[2] - stations[1]

    # Disjoint strips: every material point belongs to exactly ONE station (its
    # nearest). Used for the LE/TE point bands.
    owner  = clamp.(round.(Int, (sref .- stations[1]) ./ ds) .+ 1, 1, N_SPAN_STATIONS)
    strips = Vector{Vector{Int}}(undef, N_SPAN_STATIONS)
    nband  = Vector{Int}(undef, N_SPAN_STATIONS)
    cmid   = zeros(N_SPAN_STATIONS)   # reference mid-chord position of each strip
    cle    = zeros(N_SPAN_STATIONS)   # reference LE chord position (material)
    cte    = zeros(N_SPAN_STATIONS)   # reference TE chord position (material)
    nbrs   = Vector{Vector{Int}}(undef, N_SPAN_STATIONS)   # all points, nearest-in-span first
    for j in eachindex(stations)
        ids = findall(owner .== j)
        length(ids) >= MIN_POINTS_PER_STATION || error(
            "Span station $j has only $(length(ids)) reference points (< MIN_POINTS_PER_STATION = " *
            "$(MIN_POINTS_PER_STATION)). Reduce N_SPAN_STATIONS.")
        strips[j] = ids[sortperm(cref[ids])]          # LE first (smallest FLOWVLM x)
        nband[j]  = max(3, ceil(Int, EDGE_QUANTILE * length(ids)))
        cmid[j]   = median(cref[ids])
        cle[j]    = median(cref[strips[j][1:nband[j]]])
        cte[j]    = median(cref[strips[j][end-nband[j]+1:end]])
        nbrs[j]   = sortperm(abs.(sref .- stations[j]))
    end

    # Root station: the station closest to the reference span centre. Both
    # half-wings share it.
    j0 = argmin(abs.(stations .- SPAN_SIGN * COORD_SCALE * ROOT_SPAN_POSITION))
    (3 <= j0 <= N_SPAN_STATIONS - 2) || error("Root station $j0 is too close to a wing tip; check ROOT_SPAN_POSITION.")

    @printf("  Material subsets tracked: %d   span-axis rotation: %.2f deg\n", length(mat), rad2deg(theta))
    @printf("  Strip size: %d-%d points; LE/TE band: %d-%d points\n",
            minimum(length.(strips)), maximum(length.(strips)), minimum(nband), maximum(nband))
    @printf("  Root station: %d of %d  -> left half-wing %d stations, right half-wing %d stations\n",
            j0, N_SPAN_STATIONS, j0, N_SPAN_STATIONS - j0 + 1)

    n = N_SPAN_STATIONS
    gap = MIN_STATION_GAP_FRACTION * ds

    # ======================= PASS 1: raw station geometry ====================
    # Nothing in this pass can abort on measured data: every station of every
    # frame gets a value; gaps are bridged from the nearest valid points.
    Cs  = zeros(nf, n, 3); LEs = zeros(nf, n, 3); TEs = zeros(nf, n, 3)
    nvalid = zeros(Int, nf, n)
    reach  = zeros(nf, n)
    for k in 1:nf
        span_k, chord_k, z_k = to_vlm(Float64.(cx[:, k]), Float64.(cy[:, k]), Float64.(cz[:, k]))
        P = ii -> hcat(chord_k[ii], span_k[ii], z_k[ii])        # FLOWVLM global (x, y, z)
        for j in 1:n
            nvalid[k, j] = count(i -> valid[i, k], strips[j])
            # Local deformation fit: current position ~ affine in reference (span, chord),
            # using every valid point within one station spacing; if points are missing
            # (DIC dropout) keep adding the nearest valid points until the fit has
            # >= FIT_MIN_POINTS points spanning >= 3 station spacings.
            use = Int[]
            su_min, su_max = Inf, -Inf
            for i in nbrs[j]
                valid[i, k] || continue
                if length(use) >= FIT_MIN_POINTS && abs(sref[i] - stations[j]) > ds &&
                   (su_max - su_min) >= 3 * ds
                    break
                end
                push!(use, i)
                su_min = min(su_min, sref[i]); su_max = max(su_max, sref[i])
            end
            length(use) >= FIT_MIN_POINTS || error(
                "Frame $(frame_ids[k]) has fewer than $(FIT_MIN_POINTS) valid points on the whole wing.")
            reach[k, j] = maximum(abs.(sref[use] .- stations[j]))
            G  = hcat(ones(length(use)), sref[use] .- stations[j], cref[use] .- cmid[j])
            Pu = P(use)
            coef = G \ Pu                                       # 3x3: [origin; d/ds; d/dc]
            # Robust pass: drop mis-correlated subsets (residual far above median), refit.
            r = sqrt.(vec(sum((G * coef .- Pu).^2; dims=2)))
            rmed = median(r)
            keep = r .<= max(rmed + 3 * 1.4826 * median(abs.(r .- rmed)), 0.5e-3)
            if count(keep) >= FIT_MIN_POINTS && !all(keep)
                coef = G[keep, :] \ Pu[keep, :]
            end
            Cs[k, j, :]  = coef[1, :]                            # material point at (s_j, c_mid)
            LEs[k, j, :] = coef[1, :] .+ coef[3, :] .* (cle[j] - cmid[j])
            TEs[k, j, :] = coef[1, :] .+ coef[3, :] .* (cte[j] - cmid[j])
        end
    end

    # ======================= PASS 2: temporal de-spiking =====================
    # A running median in time leaves smooth/monotone motion unchanged and
    # removes single-frame glitches (mis-correlated DIC patches). A station whose
    # point or edges jump more than DESPIKE_MM from the median is replaced.
    despiked = falses(nf, n)
    if DESPIKE_WINDOW >= 3 && nf >= DESPIKE_WINDOW
        for j in 1:n
            medC  = hcat([running_median(Cs[:, j, d],  DESPIKE_WINDOW) for d in 1:3]...)
            medLE = hcat([running_median(LEs[:, j, d], DESPIKE_WINDOW) for d in 1:3]...)
            medTE = hcat([running_median(TEs[:, j, d], DESPIKE_WINDOW) for d in 1:3]...)
            for k in 1:nf
                dev = max(maximum(abs.(Cs[k, j, :]  .- medC[k, :])),
                          maximum(abs.(LEs[k, j, :] .- medLE[k, :])),
                          maximum(abs.(TEs[k, j, :] .- medTE[k, :])))
                if dev > DESPIKE_MM * 1.0e-3
                    Cs[k, j, :] = medC[k, :]; LEs[k, j, :] = medLE[k, :]; TEs[k, j, :] = medTE[k, :]
                    despiked[k, j] = true
                end
            end
        end
    end

    # ======================= PASS 3: half-wing lattices ======================
    frames = Vector{Any}(undef, nf)
    order_fix = zeros(nf, n)
    big_fix_frames = Int[]; reversed_frames = Int[]; far_fill_frames = Int[]
    diag_io = nothing
    if SAVE_EDGE_DIAGNOSTICS
        mkpath(SAVE_PATH)
        diag_io = open(joinpath(SAVE_PATH, RUN_NAME * "_edges.csv"), "w")
        println(diag_io, "frame,station,half,y_local,y,x_le,y_le,z_le,x_te,y_te,z_te," *
                         "n_valid,fit_reach,despiked,order_fix")
    end
    max_edge_speed = 0.0

    for k in 1:nf
        C = Cs[k, :, :]; LE = LEs[k, :, :]; TE = TEs[k, :, :]

        # Half-wing frames: x along the root chord, y along each half's mean span line.
        ex = TE[j0, :] .- LE[j0, :]
        norm(ex) > 1.0e-6 || error("Frame $(frame_ids[k]): degenerate root chord.")
        ex = ex ./ norm(ex)
        O  = LE[j0, :] .+ dot(C[j0, :] .- LE[j0, :], ex) .* ex  # on the root chord line

        halves = Any[]
        for (name, js) in (("left", collect(1:j0)), ("right", collect(j0:n)))
            others = [j for j in js if j != j0]
            R = C[others, :] .- O'
            E = eigen(Symmetric(R' * R))
            ey = E.vectors[:, argmax(E.values)]
            ey[2] < 0 && (ey = -ey)                             # +y toward right in both halves
            ey = ey .- dot(ey, ex) .* ex
            ey = ey ./ norm(ey)
            ez = cross(ex, ey)
            Oaxis = permutedims(hcat(ex, ey, ez))               # rows = local unit vectors
            loc = p -> Oaxis * (p .- O)

            d0 = loc(C[j0, :])[2]
            yl = [j == j0 ? 0.0 : loc(C[j, :])[2] - d0 for j in js]
            lle = [loc(LE[j, :]) for j in js]
            lte = [loc(TE[j, :]) for j in js]

            # FLOWVLM needs strictly increasing local y. Apply the smallest
            # least-squares correction that restores order with a minimum gap
            # (root fixed). Never aborts; large corrections are reported.
            if any(diff(yl) .< gap)
                wts = ones(length(js)); broot = findfirst(==(j0), js); wts[broot] = 1.0e12
                yfix = pav_min_gap(yl, wts, gap)
                yfix[broot] = 0.0
                for (b, j) in enumerate(js)
                    order_fix[k, j] = max(order_fix[k, j], abs(yfix[b] - yl[b]))
                end
                yl = yfix
            end

            xle = [l[1] for l in lle]; zle = [l[3] for l in lle]
            xte = [l[1] for l in lte]; zte = [l[3] for l in lte]
            if !all((xte .- xle) .> 1.0e-6)
                k == 1 && error("Frame $(frame_ids[k]) ($(name) half): chords point the wrong way in the " *
                                "first frame -- check CHORD_SIGN and the CSV coordinate convention.")
                push!(reversed_frames, frame_ids[k])            # >90 deg twist: allowed, reported
            end
            flap = atand(abs(ey[3]), ey[2])
            push!(halves, (O=copy(O), Oaxis=Oaxis, flap=flap, js=js,
                           edges=(span=yl, xle=xle, zle=zle, xte=xte, zte=zte)))
        end
        left, right = halves

        maximum(order_fix[k, :]) > REPORT_ORDER_FIX_MM * 1.0e-3 && push!(big_fix_frames, frame_ids[k])
        fill_r = [reach[k, j] for j in 1:n if nvalid[k, j] < 3]
        (!isempty(fill_r) && maximum(fill_r) > MAX_FILL_REACH_MM * 1.0e-3) && push!(far_fill_frames, frame_ids[k])

        frames[k] = (span=C[:, 2], xle=LE[:, 1], zle=LE[:, 3], xte=TE[:, 1], zte=TE[:, 3],
                     C=C, LE=LE, TE=TE, left=left, right=right)

        if diag_io !== nothing
            for (hname, h) in (("L", left), ("R", right)), (b, j) in enumerate(h.js)
                (hname == "R" && j == j0) && continue           # root written once (left)
                @printf(diag_io, "%d,%d,%s,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%d,%.6e,%d,%.6e\n",
                        frame_ids[k], j, hname, h.edges.span[b], C[j, 2],
                        LE[j, 1], LE[j, 2], LE[j, 3], TE[j, 1], TE[j, 2], TE[j, 3],
                        nvalid[k, j], reach[k, j], Int(despiked[k, j]), order_fix[k, j])
            end
        end

        if k > 1
            p = frames[k - 1]
            dle = sqrt.(vec(sum((LE .- p.LE).^2; dims=2)))
            dte = sqrt.(vec(sum((TE .- p.TE).^2; dims=2)))
            max_edge_speed = max(max_edge_speed, maximum(dle) / dt, maximum(dte) / dt)
        end
        if k == 1 || k % 100 == 0 || k == nf
            @printf("  Frame %d: mean flap L/R = %5.1f / %5.1f deg, tip LE height L/R = %+.1f / %+.1f mm\n",
                    frame_ids[k], left.flap, right.flap, 1e3 * LE[1, 3], 1e3 * LE[end, 3])
        end
    end
    diag_io !== nothing && close(diag_io)

    # ======================= Data-quality report =============================
    show_ids(v) = isempty(v) ? "none" : join(unique(v)[1:min(end, 15)], ", ") * (length(unique(v)) > 15 ? ", ..." : "")
    println("  ---- measured-geometry quality report ----")
    @printf("  Frames with DIC gaps bridged: %d of %d (largest bridge %.1f mm)\n",
            count(k -> any(nvalid[k, :] .< 3), 1:nf), nf,
            1e3 * maximum([nvalid[k, j] < 3 ? reach[k, j] : 0.0 for k in 1:nf, j in 1:n]))
    @printf("  Station positions de-spiked in time: %d (in %d frames)\n",
            count(despiked), count(k -> any(despiked[k, :]), 1:nf))
    @printf("  Station-order corrections: %d frames, largest %.2f mm\n",
            count(k -> any(order_fix[k, :] .> 0), 1:nf), 1e3 * maximum(order_fix))
    println("  Frames with order correction > $(REPORT_ORDER_FIX_MM) mm: ", show_ids(big_fix_frames))
    println("  Frames bridging > $(MAX_FILL_REACH_MM) mm of missing span: ", show_ids(far_fill_frames))
    println("  Frames with a chord twisted past 90 deg: ", show_ids(reversed_frames))
    (isempty(big_fix_frames) && isempty(far_fill_frames)) || @warn(
        "Some frames needed large geometric corrections (listed above). The run continues; " *
        "inspect those frames with csv_viz.py and the _edges.csv columns despiked/order_fix/fit_reach.")
    @printf("  Max LE/TE speed between frames: %.3f m/s (U_INF = %.3f m/s)\n", max_edge_speed, U_INF)
    max_edge_speed > 20 * max(U_INF, 1.0) && @warn(
        "Edge speeds look very high relative to U_INF -- check CAMERA_FPS / FRAME_STRIDE.")
    return frames
end

"Find every expected frame and return filenames in numerical frame order."
function find_frame_files(frame_dir::AbstractString)
    isdir(frame_dir) || error("FRAME_DIR does not exist: $frame_dir")
    matches = Tuple{Int,String}[]
    for name in readdir(frame_dir)
        m = match(FRAME_REGEX, name)
        m === nothing && continue
        id = parse(Int, m.captures[1])
        FIRST_FRAME_ID <= id <= LAST_FRAME_ID || continue
        push!(matches, (id, joinpath(frame_dir, name)))
    end
    sort!(matches; by=first)

    found_ids = first.(matches)
    expected_ids = collect(FIRST_FRAME_ID:LAST_FRAME_ID)
    missing_ids = setdiff(expected_ids, found_ids)
    if !isempty(missing_ids)
        n_show = min(length(missing_ids), 20)
        missing_summary = join(missing_ids[1:n_show], ", ")
        error("Missing $(length(missing_ids)) CSV frame(s). First missing IDs: " *
              "$(missing_summary). Check FRAME_DIR/FRAME_REGEX.")
    end
    length(matches) == length(expected_ids) || error("Unexpected number of CSV frame files.")
    return last.(matches)
end

# =============================================================================
# CONSTRUCT / UPDATE A FLOWVLM WING FROM MEASURED EDGE CURVES
# =============================================================================

"Build a FLOWVLM Wing with one spanwise horseshoe panel per adjacent station."
function build_vlm_wing(edges)
    n = length(edges.span)
    n >= 3 || error("At least three span stations are required.")

    dx = edges.xte .- edges.xle
    dz = edges.zte .- edges.zle
    chord = hypot.(dx, dz)
    all(chord .> 1.0e-6) || error("Extracted geometry contains a zero-length chord.")

    # FLOWVLM addchord uses z_TE = z_LE - c*sin(twist).
    twist_deg = rad2deg.(atan.(-dz, dx))

    wing = vlm.Wing(edges.xle[1], edges.span[1], edges.zle[1],
                    chord[1], twist_deg[1])
    for j in 2:n
        vlm.addchord(wing,
                     edges.xle[j], edges.span[j], edges.zle[j],
                     chord[j], twist_deg[j], 1)
    end
    return wing
end

"""
Update the already-registered Wing in place, preserving object identity.
FLOWUnsteady's vehicle and tilting-system hierarchy holds references to this
same Wing object, so replacing the object would disconnect the solver systems.
"""
function update_vlm_wing_geometry!(destination, edges)
    source = build_vlm_wing(edges)

    # Geometry/design fields that define FLOWVLM's spanwise lattice.
    for field in (:leftxl, :lefty, :leftzl, :leftchord, :leftchordtwist, :m)
        setfield!(destination, field, getfield(source, field))
    end
    for field in (:_xlwingdcr, :_xtwingdcr, :_ywingdcr, :_zlwingdcr, :_ztwingdcr,
                  :_xm, :_ym, :_zm, :_xn, :_yn, :_zn)
        dst = getfield(destination, field)
        src = getfield(source, field)
        length(dst) == length(src) || error(
            "Panel topology changed between CSV frames (field $field: " *
            "$(length(dst)) vs $(length(src))). Keep N_SPAN_STATIONS fixed."
        )
        copyto!(dst, src)
    end

    # The old horseshoes/circulation are not geometrically valid after the
    # coordinates change. FLOWUnsteady snapshots the previous step before this
    # callback and transfers the previous Gamma solution during precalculations.
    destination._HSs = nothing
    destination.sol = Dict{String,Any}()
    return destination
end

# FLOWVLM frame convention, detected on first use: `nothing` = not yet checked,
# false = pass Oaxis as is (rows = local unit vectors), true = pass its transpose.
const OAXIS_TRANSPOSE = Ref{Union{Nothing,Bool}}(nothing)

"""
Place a half-wing (geometry stored in its local frame) at origin `O` with local
unit vectors as the rows of `Oaxis`. On the first call the convention FLOWVLM
uses for `setcoordsystem` is verified against the control points, so a
convention mismatch can never silently produce a mirrored/rotated wing.
"""
function set_half_frame!(wing, O::Vector{Float64}, Oaxis::Matrix{Float64})
    if OAXIS_TRANSPOSE[] === nothing
        for tr in (false, true)
            vlm.setcoordsystem(wing, O, tr ? Matrix(permutedims(Oaxis)) : Oaxis)
            ok = true
            for i in unique([1, vlm.get_m(wing)])
                local_cp = [wing._xm[i], wing._ym[i], wing._zm[i]]
                expected = O .+ permutedims(Oaxis) * local_cp     # local -> global
                got = vlm.getControlPoint(wing, i)
                norm(got .- expected) <= 1.0e-9 * (1 + norm(expected)) || (ok = false)
            end
            if ok
                OAXIS_TRANSPOSE[] = tr
                println("  FLOWVLM frame convention verified (Oaxis passed ",
                        tr ? "transposed" : "as rows", ").")
                return wing
            end
        end
        error("Could not reproduce FLOWVLM's local->global transform for the half-wing frames. " *
              "This FLOWVLM version may store geometry differently; the half-wing approach " *
              "needs adapting to it.")
    end
    vlm.setcoordsystem(wing, O, OAXIS_TRANSPOSE[] ? Matrix(permutedims(Oaxis)) : Oaxis)
    return wing
end

# =============================================================================
# MAIN SIMULATION
# =============================================================================

"""
Flapping period (in loaded time steps) from the autocorrelation of a signal,
taken as the highest autocorrelation peak after its first zero crossing.
Returns `nothing` if the signal is too short or not clearly periodic.
"""
function estimate_period(sig::Vector{Float64}; min_peak::Float64=0.3)
    n = length(sig)
    n >= 8 || return nothing
    x = sig .- mean(sig)
    denom = sum(abs2, x)
    denom > 0 || return nothing
    r = [sum(x[1:n-L] .* x[1+L:n]) / denom for L in 1:(n ÷ 2)]
    z = findfirst(<(0), r)
    z === nothing && return nothing
    seg = r[z:end]
    isempty(seg) && return nothing
    i = argmax(seg)
    seg[i] >= min_peak || return nothing
    return z - 1 + i
end

function main()
    println("="^78)
    println("FLOWUnsteady: CSV-measured flapping wing")
    println("="^78)

    isfinite(CAMERA_FPS) && CAMERA_FPS > 0 || error("CAMERA_FPS must be positive.")
    FRAME_STRIDE >= 1 || error("FRAME_STRIDE must be >= 1.")
    0 < SIM_FRACTION <= 1 || error("SIM_FRACTION must be in (0, 1].")
    all_files = find_frame_files(FRAME_DIR)
    n_sim = SIM_MAX_FRAMES === nothing ? ceil(Int, SIM_FRACTION * length(all_files)) :
                                         min(Int(SIM_MAX_FRAMES), length(all_files))
    frame_files = all_files[1:n_sim][1:FRAME_STRIDE:end]
    frame_ids = [parse(Int, match(FRAME_REGEX, basename(f)).captures[1]) for f in frame_files]
    length(frame_files) >= 2 || error("Need at least two frames after applying SIM_FRACTION/FRAME_STRIDE.")
    dt = FRAME_STRIDE / CAMERA_FPS

    println("Using frames $(frame_ids[1])-$(frame_ids[end]) of $(length(all_files)) " *
            "($(round(100 * n_sim / length(all_files); digits=1))% of the record), every $(FRAME_STRIDE) frame(s)")
    println("Time step: $(dt) s  [CAMERA_FPS = $(CAMERA_FPS)]")

    # Current geometry of every frame = reference X,Y,Z + displacement U,V,W,
    # reduced to LE/TE curves of fixed material strips.
    measured_frames = load_measured_kinematics(frame_files, frame_ids; dt=dt)

    # Flapping period from the mean wing-tip height; trim to whole cycles.
    tip_z = [0.5 * (f.zle[1] + f.zle[end]) for f in measured_frames]
    period = estimate_period(tip_z)
    if period === nothing
        @warn("Could not detect a clear flapping period in the loaded frames " *
              "(fewer than ~2 cycles?). Running all loaded frames; consider a larger SIM_FRACTION.")
    else
        T_flap = period * dt
        @printf("  Flapping period: %d steps = %d camera frames = %.5f s  (f = %.3f Hz)\n",
                period, period * FRAME_STRIDE, T_flap, 1 / T_flap)
        ncycles = (length(measured_frames) - 1) ÷ period
        if TRIM_TO_WHOLE_CYCLES && ncycles >= 1
            keep = 1 + ncycles * period
            resize!(measured_frames, keep)
            resize!(frame_ids, keep)
            @printf("  Trimmed to %d whole cycle(s): frames %d-%d (%d steps)\n",
                    ncycles, frame_ids[1], frame_ids[end], keep - 1)
        else
            @printf("  Loaded frames cover %.2f cycles\n", (length(measured_frames) - 1) / period)
        end
    end

    nframes = length(measured_frames)
    nsteps = nframes - 1
    ttot = nsteps * dt
    @printf("  Simulated duration: %.5f s  (%d steps)\n", ttot, nsteps)

    first_edges = measured_frames[1]
    span = first_edges.span
    chord_lengths = hypot.(first_edges.xte .- first_edges.xle,
                           first_edges.zte .- first_edges.zle)
    wingspan = maximum(span) - minimum(span)
    mean_chord = mean(chord_lengths)
    median_chord = median(chord_lengths)

    println("Measured first-frame geometry:")
    @printf("  Span:        %.5f m\n", wingspan)
    @printf("  Mean chord:  %.5f m\n", mean_chord)
    @printf("  Median chord:%.5f m\n", median_chord)
    @printf("  VLM panels:  %d\n", N_SPAN_STATIONS - 1)
    if period !== nothing
        kred = pi * (1 / (period * dt)) * median_chord / max(U_INF, 1.0e-12)
        @printf("  Reduced frequency k = pi*f*c/U_INF (median chord): %.3f\n", kred)
    end

    # Two half-wings that share the root chord. Each has its own coordinate
    # frame, tilted every frame to that half's mean flap angle, so its chords
    # stay ordered along its own span axis even when the wing flaps steeply.
    f1 = measured_frames[1]
    wingL = build_vlm_wing(f1.left.edges)
    wingR = build_vlm_wing(f1.right.edges)
    set_half_frame!(wingL, f1.left.O,  f1.left.Oaxis)
    set_half_frame!(wingR, f1.right.O, f1.right.Oaxis)

    # The same Wing objects are registered in the aerodynamic system and the
    # (identity) tilting system. The callback changes them in place.
    system = vlm.WingSystem()
    vlm.addwing(system, "LeftWing",  wingL)
    vlm.addwing(system, "RightWing", wingR)

    tilt_system = vlm.WingSystem()
    vlm.addwing(tilt_system, "LeftWing",  wingL)
    vlm.addwing(tilt_system, "RightWing", wingR)

    Vinf(X, t) = U_INF .* [cosd(AOA_DEG), 0.0, sind(AOA_DEG)]
    vlm.setVinf(system, Vinf)

    vehicle = uns.VLMVehicle(
        system;
        tilting_systems=(tilt_system,),
        vlm_system=system,
        wake_system=system,
        V=zeros(3),
        W=zeros(3)
    )

    # FLOWUnsteady calls each KinematicManeuver angle function before the VLM
    # solve at each step. It calls it once for the initial frame and once for
    # every subsequent step. nsteps=nframes-1 therefore consumes all CSVs.
    frame_counter = Ref(0)
    function csv_geometry_callback(t_normalized)
        frame_counter[] += 1
        k = frame_counter[]
        k <= nframes || error(
            "FLOWUnsteady requested more geometry updates than CSV frames. " *
            "Do not call plot_maneuver() on this callback-driven maneuver."
        )
        fk = measured_frames[k]
        if k > 1
            # FLOWUnsteady must keep each half-wing's frame between steps.
            pk = measured_frames[k - 1]
            for (w, h) in ((wingL, pk.left), (wingR, pk.right))
                norm(w.O .- h.O) < 1.0e-9 || error(
                    "The half-wing frame origin changed outside the callback before frame $k; " *
                    "FLOWUnsteady is overriding per-wing frames in this version.")
            end
        end
        update_vlm_wing_geometry!(wingL, fk.left.edges)
        update_vlm_wing_geometry!(wingR, fk.right.edges)
        set_half_frame!(wingL, fk.left.O,  fk.left.Oaxis)
        set_half_frame!(wingR, fk.right.O, fk.right.Oaxis)
        if k == 1 || k % 100 == 0 || k == nframes
            @printf("  Applied measured geometry: frame %d / %d (t/T=%.6f), flap L/R %.1f / %.1f deg\n",
                    k, nframes, t_normalized, fk.left.flap, fk.right.flap)
        end
        return [0.0, 0.0, 0.0]   # no synthetic rigid-body rotation
    end

    Vvehicle(t) = [0.0, 0.0, 0.0]    # keep body origin fixed; inflow is prescribed by Vinf
    anglevehicle(t) = [0.0, 0.0, 0.0]
    maneuver = uns.KinematicManeuver(
        (csv_geometry_callback,),
        (),
        Vvehicle,
        anglevehicle
    )

    # The CSV timebase determines the simulation duration and time step.
    Vref = max(U_INF, 1.0e-6)
    RPMref = 120.0
    simulation = uns.Simulation(
        vehicle, maneuver, Vref, RPMref, ttot;
        Vinit=zeros(3),
        Winit=zeros(3),
        t=0.0
    )

    # Smoothing values are scaled to the measured wing rather than using the
    # much larger dimensions from the earlier generic prescribed-wing example.
    sigma_vlm_surf = wingspan / 60.0
    sigma_vpm_overwrite = max(1.0e-4, 0.10 * median_chord)
    sigma_rotor_surf = sigma_vlm_surf  # no rotors, but run_simulation requires > 0

    max_particles_est = ceil(Int,
        (nsteps + 2) * (2 * vlm.get_m(vehicle.wake_system) * (P_PER_STEP + 1) + P_PER_STEP)
    )
    max_particles = min(MAX_PARTICLES, max_particles_est)

    println("Simulation settings:")
    @printf("  nsteps:       %d\n", nsteps)
    @printf("  dt:           %.8g s\n", dt)
    @printf("  total time:   %.8g s\n", ttot)
    @printf("  inflow:       %.4f m/s at %.3f deg\n", U_INF, AOA_DEG)
    @printf("  max particles: %d (estimate before cap: %d)\n", max_particles, max_particles_est)
    println("  wake coupled: $WAKE_COUPLED")

    mkpath(SAVE_PATH)

    # Keep lightweight built-in monitors; no airfoil polar/force-monitor CSV
    # is required for the kinematics-driven VLM/VPM run.
    state_monitor = uns.generate_monitor_statevariables(
        save_path=SAVE_PATH,
        figname="measured_wing_vehicle_states"
    )
    enstrophy_monitor = uns.generate_monitor_enstrophy(
        save_path=SAVE_PATH,
        figname="measured_wing_flow_energy"
    )
    runtime_function = uns.concatenate(state_monitor, enstrophy_monitor)

    println("Starting FLOWUnsteady simulation...")
    uns.run_simulation(simulation, nsteps;
        Vinf=Vinf,
        rho=RHO,
        mu=MU,
        tquit=ttot,
        p_per_step=P_PER_STEP,
        max_particles=max_particles,
        max_static_particles=nothing,
        vpm_integration=VPM_INTEGRATION,
        vpm_viscous=VPM_VISCOUS,
        vpm_SFS=VPM_SFS,
        sigma_vlm_surf=sigma_vlm_surf,
        sigma_vlm_solver=SIGMA_VLM_SOLVER,
        sigma_rotor_surf=sigma_rotor_surf,
        sigma_vpm_overwrite=sigma_vpm_overwrite,
        sigmafactor_vpmonvlm=SIGMA_FACTOR_VPM_ON_VLM,
        vlm_vortexsheet=VLM_VORTEX_SHEET,
        vlm_rlx=VLM_RLX,
        vlm_init=true,
        wake_coupled=WAKE_COUPLED,
        hubtiploss_correction=nothing,
        shed_starting=SHED_STARTING,
        shed_unsteady=SHED_UNSTEADY,
        unsteady_shedcrit=UNSTEADY_SHEDCRIT,
        extra_runtime_function=runtime_function,
        save_horseshoes=true,
        save_path=SAVE_PATH,
        run_name=RUN_NAME,
        nsteps_save=SAVE_EVERY_N_STEPS,
        prompt=false,
        verbose=true,
        save_wopwopin=false
    )

    frame_counter[] == nframes || @warn(
        "Only $(frame_counter[]) of $(nframes) CSV frames were applied. " *
        "Check the FLOWUnsteady stepping convention/version."
    )

    # Optional post-processing: convert VPM particles into an Eulerian grid
    # for ParaView. This is computationally/memory intensive, so it is disabled
    # by default. Enable COMPUTE_FLUID_DOMAIN after verifying the particle run.
    if COMPUTE_FLUID_DOMAIN
        println("Computing Eulerian fluid-domain fields from the VPM wake...")
        L_domain = wingspan
        dx_domain = L_domain / 50
        dy_domain = L_domain / 50
        dz_domain = L_domain / 50
        Pmin_domain = L_domain .* [-0.25, -1.2, -0.75]
        Pmax_domain = L_domain .* [ 6.00,  1.2,  0.75]
        NDIVS_domain = ceil.(Int, (Pmax_domain .- Pmin_domain) ./
                                  [dx_domain, dy_domain, dz_domain])
        nnodes_domain = prod(NDIVS_domain .+ 1)
        maxparticles_domain = Int(2.5e6 + nnodes_domain)
        fmm_domain = vpm.FMM(; p=4, ncrit=50, theta=0.4, phi=0.3)
        f_sigma_domain = 0.5
        maxsigma_domain = L_domain / 10
        maxmagGamma_domain = Inf

        fluid_domain_nums = collect(0:FDOM_EVERY_N_STEPS:nsteps)
        if last(fluid_domain_nums) != nsteps
            push!(fluid_domain_nums, nsteps)
        end
        fdom_save_path = joinpath(SAVE_PATH, "fluid_domain")
        gt.create_path(fdom_save_path, false)

        preprocessing_pfield = uns.generate_preprocessing_fluiddomain_pfield(
            maxsigma_domain, maxmagGamma_domain;
            verbose=true, v_lvl=1
        )
        uns.computefluiddomain(
            Pmin_domain, Pmax_domain, NDIVS_domain,
            maxparticles_domain,
            fluid_domain_nums, SAVE_PATH, RUN_NAME * "_pfield";
            Oaxis=gt.rotation_matrix2(0.0, 0.0, 0.0),
            fmm=fmm_domain,
            f_sigma=f_sigma_domain,
            save_path=fdom_save_path,
            file_pref=RUN_NAME * "_fdom",
            grid_names=["_fdom"],
            other_file_prefs=[RUN_NAME * "_staticpfield"],
            other_read_paths=[SAVE_PATH],
            userfunction_pfield=preprocessing_pfield,
            verbose=true,
            v_lvl=0
        )
        println("Eulerian fluid-domain files saved in: $fdom_save_path")
    end

    println("="^78)
    println("Simulation completed.")
    println("Results: $SAVE_PATH")
    println("Open the generated numbered VTK outputs in ParaView to inspect")
    println("the deforming wing and its shed VPM wake over time.")
    COMPUTE_FLUID_DOMAIN && println("Eulerian field output directory: ", joinpath(SAVE_PATH, "fluid_domain"))
    println("="^78)
end

main()
