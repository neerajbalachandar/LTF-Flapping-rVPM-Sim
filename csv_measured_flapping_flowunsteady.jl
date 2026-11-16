# =============================================================================
# FLOWUnsteady: flapping wing driven by measured high-speed-camera CSV frames
# =============================================================================
# One-file implementation.  No sinusoidal flapping law is used.
#
# INPUT CSV FORMAT (as in frame_000027_0.csv supplied with this request):
#   X, Y, Z, ..., sigma, ...
#   sigma > 0 : valid reconstructed wing-surface point
#   sigma < 0 : invalid/padded point
#   U, V, W   : not assumed to be surface velocities; the VLM mesh velocity is
#               computed by FLOWUnsteady from the measured geometry change
#               between consecutive frames.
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

# Coordinate calibration. The supplied sample is approximately 330 mm span,
# so millimetres -> metres is a reasonable initial assumption.
const COORD_SCALE = 1.0e-3
const SPAN_SIGN    =  1.0   # FLOWVLM +y = +CSV X
const CHORD_SIGN   = -1.0   # FLOWVLM +x = -CSV Y (LE at CSV Y max)
const Z_SIGN       =  1.0   # FLOWVLM +z = +CSV Z

# Spanwise VLM resolution. 100 stations means 99 spanwise horseshoe panels.
const N_SPAN_STATIONS = 100
const EDGE_QUANTILE   = 0.05
const MIN_POINTS_PER_STATION = 20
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

"Return a named numeric CSV column, allowing whitespace around header names."
function csv_numeric_column(table, requested_name::AbstractString, filepath::AbstractString)
    names = collect(propertynames(table))
    idx = findfirst(n -> lowercase(strip(replace(string(n), "\"" => ""))) ==
                         lowercase(requested_name), names)
    idx === nothing && error("CSV '$filepath' is missing required column '$requested_name'. " *
                              "Found columns: $(join(string.(names), ", "))")
    return Float64.(getproperty(table, names[idx]))
end

"Read one CSV frame and reduce its 3-D surface point cloud to LE/TE curves."
function extract_wing_edges(filepath::AbstractString; frame_id::Int=0)
    table = CSV.File(filepath; stripwhitespace=true)

    X     = csv_numeric_column(table, "X", filepath)
    Y     = csv_numeric_column(table, "Y", filepath)
    Z     = csv_numeric_column(table, "Z", filepath)
    sigma = csv_numeric_column(table, "sigma", filepath)

    # The supplied data uses sigma=-1 for padded/invalid points and sigma>0
    # for reconstructed points on the wing surface.
    valid = (sigma .> 0.0) .& isfinite.(X) .& isfinite.(Y) .& isfinite.(Z)
    count(valid) >= 100 || error("Frame $frame_id has only $(count(valid)) valid surface points: $filepath")

    # Map measured coordinates into FLOWVLM's conventional axes:
    # x = chord, y = span, z = out-of-plane displacement.
    span  = SPAN_SIGN  .* COORD_SCALE .* X[valid]
    chord = CHORD_SIGN .* COORD_SCALE .* Y[valid]
    z     = Z_SIGN     .* COORD_SCALE .* Z[valid]

    smin, smax = extrema(span)
    span_width = smax - smin
    span_width > 1.0e-8 || error("Frame $frame_id has negligible span extent.")

    stations = collect(range(smin, smax; length=N_SPAN_STATIONS))
    ds = stations[2] - stations[1]
    bin_radius = 0.65 * ds

    x_le = Vector{Float64}(undef, N_SPAN_STATIONS)
    z_le = Vector{Float64}(undef, N_SPAN_STATIONS)
    x_te = Vector{Float64}(undef, N_SPAN_STATIONS)
    z_te = Vector{Float64}(undef, N_SPAN_STATIONS)

    for j in eachindex(stations)
        s = stations[j]
        ids = findall(abs.(span .- s) .<= bin_radius)

        # Wing tips contain fewer points. Use the nearest available surface
        # points there rather than creating an empty/ill-conditioned strip.
        if length(ids) < MIN_POINTS_PER_STATION
            n_take = min(MIN_POINTS_PER_STATION, length(span))
            ids = partialsortperm(abs.(span .- s), 1:n_take)
        end
        length(ids) >= 5 || error("Insufficient points near span station $j in frame $frame_id")

        c_local = chord[ids]
        z_local = z[ids]
        q_le = quantile(c_local, EDGE_QUANTILE)
        q_te = quantile(c_local, 1.0 - EDGE_QUANTILE)
        i_le = findall(c_local .<= q_le)
        i_te = findall(c_local .>= q_te)
        isempty(i_le) && (i_le = [argmin(c_local)])
        isempty(i_te) && (i_te = [argmax(c_local)])

        # Robust edge estimates from the extreme chordwise point bands.
        x_le[j] = median(c_local[i_le])
        z_le[j] = median(z_local[i_le])
        x_te[j] = median(c_local[i_te])
        z_te[j] = median(z_local[i_te])
    end

    chord_projection = x_te .- x_le
    all(chord_projection .> 1.0e-6) || error(
        "Frame $frame_id has reversed/degenerate chord orientation. " *
        "Check CHORD_SIGN and the CSV coordinate convention."
    )

    return (span=stations, xle=x_le, zle=z_le, xte=x_te, zte=z_te)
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

# =============================================================================
# MAIN SIMULATION
# =============================================================================

function main()
    println("="^78)
    println("FLOWUnsteady: CSV-measured flapping wing")
    println("="^78)

    isfinite(CAMERA_FPS) && CAMERA_FPS > 0 || error("CAMERA_FPS must be positive.")
    frame_files = find_frame_files(FRAME_DIR)
    nframes = length(frame_files)
    nsteps = nframes - 1
    ttot = nsteps / CAMERA_FPS
    dt = 1.0 / CAMERA_FPS

    println("Reading $(nframes) CSV frames...")
    println("Frame interval: $(dt) s; total record duration: $(ttot) s")

    # Only the reduced edge curves are retained in memory, not the raw CSVs.
    measured_frames = Vector{Any}(undef, nframes)
    for i in eachindex(frame_files)
        frame_id = FIRST_FRAME_ID + i - 1
        measured_frames[i] = extract_wing_edges(frame_files[i]; frame_id=frame_id)
        if i == 1 || i % 100 == 0 || i == nframes
            @printf("  Processed frame %d / %d\n", i, nframes)
        end
    end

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

    # Build one full-span wing. The supplied sample's X range crosses zero,
    # which is treated as one continuous left-to-right span.
    wing = build_vlm_wing(first_edges)

    # The same Wing object is registered in the aerodynamic system and the
    # (identity) tilting system. The callback changes the Wing in place.
    system = vlm.WingSystem()
    vlm.addwing(system, "MeasuredWing", wing)

    tilt_system = vlm.WingSystem()
    vlm.addwing(tilt_system, "MeasuredWing", wing)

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
        update_vlm_wing_geometry!(wing, measured_frames[k])
        if k == 1 || k % 100 == 0 || k == nframes
            @printf("  Applied measured geometry: frame %d / %d (t/T=%.6f)\n",
                    k, nframes, t_normalized)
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
