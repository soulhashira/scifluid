use std::path::PathBuf;

use clap::Parser;
use serde::Deserialize;

use scifluid_core::{Solver, Vec3};
use scifluid_io::{ScalarField, VectorField, write_vtk_frame};
use scifluid_kernels::WendlandC2;
use scifluid_sph::{SphConfig, SphState, WcsphSolver, DfsphSolver};

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(name = "scifluid", about = "Scientific fluid simulation engine")]
struct Cli {
    /// Path to TOML scene configuration file
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Solver to use: wcsph, dfsph, eulerian, mpm, particles
    #[arg(short, long, default_value = "wcsph")]
    solver: String,

    /// Output directory for VTK frames
    #[arg(short, long, default_value = "output")]
    output: PathBuf,

    /// Total simulation time in seconds
    #[arg(short, long, default_value_t = 1.0)]
    time: f64,

    /// Output a VTK frame every N steps
    #[arg(long, default_value_t = 10)]
    frame_interval: usize,

    /// Dry run: validate config and exit without simulating
    #[arg(long)]
    dry_run: bool,

    /// Print solver info and exit
    #[arg(long)]
    info: bool,
}

// ---------------------------------------------------------------------------
// TOML scene config
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SceneConfig {
    simulation: SimulationSection,
    fluid: Option<FluidSection>,
    domain: Option<DomainSection>,
    fluid_block: Option<FluidBlockSection>,
    gravity: Option<GravitySection>,
}

#[derive(Deserialize)]
struct SimulationSection {
    solver: Option<String>,
    total_time: Option<f64>,
    frame_interval: Option<usize>,
}

#[derive(Deserialize)]
struct FluidSection {
    rho_0: Option<f64>,
    smoothing_length: Option<f64>,
    speed_of_sound: Option<f64>,
    viscosity_alpha: Option<f64>,
}

#[derive(Deserialize)]
struct DomainSection {
    min: [f64; 3],
    max: [f64; 3],
}

#[derive(Deserialize)]
struct FluidBlockSection {
    min: [f64; 3],
    max: [f64; 3],
}

#[derive(Deserialize)]
struct GravitySection {
    x: f64,
    y: f64,
    z: f64,
}

// ---------------------------------------------------------------------------
// Solver info
// ---------------------------------------------------------------------------

fn print_solver_info() {
    println!("scifluid -- available solvers:");
    println!();
    println!("  wcsph      Weakly Compressible SPH (Tait EOS, Monaghan viscosity)");
    println!("  dfsph      Divergence-Free SPH (Bender & Koschier 2015)");
    println!("  eulerian   Incompressible Euler on a MAC grid (fractional step)");
    println!("  mpm        Material Point Method (APIC transfer)");
    println!("  particles  Visual particle effects (fire, smoke, sparks)");
    println!();
    println!("Kernels: Wendland C2 (default), Wendland C4, Cubic Spline");
    println!("Output:  VTK PolyData (.vtp) for ParaView visualization");
}

// ---------------------------------------------------------------------------
// Build SphConfig from scene
// ---------------------------------------------------------------------------

fn sph_config_from_scene(scene: &SceneConfig) -> SphConfig<f64> {
    let mut cfg = SphConfig::<f64>::default();

    if let Some(ref fluid) = scene.fluid {
        if let Some(rho_0) = fluid.rho_0 {
            cfg.rho_0 = rho_0;
        }
        if let Some(h) = fluid.smoothing_length {
            cfg.smoothing_length = h;
            cfg.particle_spacing = h / 1.3;
        }
        if let Some(cs) = fluid.speed_of_sound {
            cfg.speed_of_sound = cs;
        }
        if let Some(alpha) = fluid.viscosity_alpha {
            cfg.viscosity_alpha = alpha;
        }
    }

    if let Some(ref domain) = scene.domain {
        cfg.domain_min = Vec3::new(domain.min[0], domain.min[1], domain.min[2]);
        cfg.domain_max = Vec3::new(domain.max[0], domain.max[1], domain.max[2]);
    }

    if let Some(ref g) = scene.gravity {
        cfg.gravity = Vec3::new(g.x, g.y, g.z);
    }

    cfg
}

// ---------------------------------------------------------------------------
// Build SphState from scene
// ---------------------------------------------------------------------------

fn sph_state_from_scene(scene: &SceneConfig, cfg: &SphConfig<f64>) -> SphState<f64> {
    let spacing = cfg.particle_spacing;
    let mass = cfg.rho_0 * spacing * spacing * spacing;

    let mut state = SphState::<f64>::with_capacity(10_000);

    if let Some(ref block) = scene.fluid_block {
        let block_min = Vec3::new(block.min[0], block.min[1], block.min[2]);
        let block_max = Vec3::new(block.max[0], block.max[1], block.max[2]);
        state.add_fluid_block(block_min, block_max, spacing, mass);
    }

    // Add boundary walls (floor, left, right, back, front)
    let d_min = cfg.domain_min;
    let d_max = cfg.domain_max;

    // Floor
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_min.z),
        Vec3::new(d_max.x, d_min.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    // Left wall (x = d_min.x)
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_min.z),
        Vec3::new(d_min.x, d_max.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    // Right wall (x = d_max.x)
    state.add_boundary_wall(
        Vec3::new(d_max.x, d_min.y, d_min.z),
        Vec3::new(d_max.x, d_max.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    // Back wall (z = d_min.z)
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_min.z),
        Vec3::new(d_max.x, d_max.y, d_min.z),
        spacing,
        cfg.rho_0,
    );

    // Front wall (z = d_max.z)
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_max.z),
        Vec3::new(d_max.x, d_max.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    state
}

// ---------------------------------------------------------------------------
// Run simulation
// ---------------------------------------------------------------------------

fn run_sph_simulation<S: Solver<f64, Config = SphConfig<f64>, State = SphState<f64>>>(
    solver: &mut S,
    state: &mut SphState<f64>,
    total_time: f64,
    frame_interval: usize,
    output_dir: &std::path::Path,
) {
    std::fs::create_dir_all(output_dir).expect("Failed to create output directory");

    solver.initialize(state);

    println!(
        "Starting {} simulation: {} fluid particles, {} boundary particles",
        solver.name(),
        state.fluid_count(),
        state.boundary.len(),
    );
    println!("Total time: {:.4} s", total_time);
    println!("Output: {}", output_dir.display());
    println!();

    let mut t = 0.0_f64;
    let mut step = 0_usize;
    let mut frame = 0_usize;

    // Write initial frame
    write_frame(output_dir, frame, state);
    frame += 1;

    while t < total_time {
        let dt_cfl = solver.compute_cfl_dt(state);
        let dt = dt_cfl.min(total_time - t);
        let dt_actual = solver.step(state, dt);
        t += dt_actual;
        step += 1;

        if step % frame_interval == 0 {
            let cq = solver.conserved_quantities(state);
            println!(
                "[step {}] t={:.4} dt={:.6} v_max={:.4}",
                step, t, dt_actual, cq.max_velocity,
            );
            write_frame(output_dir, frame, state);
            frame += 1;
        }
    }

    let cq = solver.conserved_quantities(state);
    println!();
    println!("Simulation complete: {} steps, {:.4} s", step, t);
    println!(
        "Final: KE={:.6} PE={:.6} v_max={:.4}",
        cq.kinetic_energy, cq.potential_energy, cq.max_velocity,
    );
    println!("Frames written: {}", frame);
}

fn write_frame(output_dir: &std::path::Path, frame: usize, state: &SphState<f64>) {
    let density_data: Vec<f64> = state.density.clone();
    let pressure_data: Vec<f64> = state.pressure.clone();

    let scalars = [
        ScalarField {
            name: "density",
            data: &density_data,
        },
        ScalarField {
            name: "pressure",
            data: &pressure_data,
        },
    ];

    let vectors = [VectorField {
        name: "velocity",
        data: &state.velocity,
    }];

    if let Err(e) = write_vtk_frame(output_dir, "fluid", frame, &state.position, &scalars, &vectors) {
        eprintln!("Warning: failed to write frame {}: {}", frame, e);
    }
}

// ---------------------------------------------------------------------------
// Default demo (no config)
// ---------------------------------------------------------------------------

fn run_default_demo(cli: &Cli) {
    println!("scifluid -- dam break demo (WCSPH)");
    println!("==================================");
    println!();

    let cfg = SphConfig::<f64>::default();
    let spacing = cfg.particle_spacing;
    let mass = cfg.rho_0 * spacing * spacing * spacing;

    let mut state = SphState::<f64>::with_capacity(10_000);

    // 10x20x10 particle block
    let nx = 10;
    let ny = 20;
    let nz = 10;
    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let x = ix as f64 * spacing;
                let y = iy as f64 * spacing;
                let z = iz as f64 * spacing;
                state.add_fluid(Vec3::new(x, y, z), Vec3::zero(), mass);
            }
        }
    }

    // Add boundary walls
    let d_min = cfg.domain_min;
    let d_max = cfg.domain_max;

    // Floor
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_min.z),
        Vec3::new(d_max.x, d_min.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    // Left wall
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_min.z),
        Vec3::new(d_min.x, d_max.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    // Right wall
    state.add_boundary_wall(
        Vec3::new(d_max.x, d_min.y, d_min.z),
        Vec3::new(d_max.x, d_max.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    // Back wall
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_min.z),
        Vec3::new(d_max.x, d_max.y, d_min.z),
        spacing,
        cfg.rho_0,
    );

    // Front wall
    state.add_boundary_wall(
        Vec3::new(d_min.x, d_min.y, d_max.z),
        Vec3::new(d_max.x, d_max.y, d_max.z),
        spacing,
        cfg.rho_0,
    );

    let mut solver = WcsphSolver::with_kernel(cfg, WendlandC2);

    run_sph_simulation(
        &mut solver,
        &mut state,
        cli.time,
        cli.frame_interval,
        &cli.output,
    );
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let cli = Cli::parse();

    if cli.info {
        print_solver_info();
        return;
    }

    if let Some(ref config_path) = cli.config {
        // Load and parse TOML config
        let toml_str = std::fs::read_to_string(config_path).unwrap_or_else(|e| {
            eprintln!("Error reading config file '{}': {}", config_path.display(), e);
            std::process::exit(1);
        });

        let scene: SceneConfig = toml::from_str(&toml_str).unwrap_or_else(|e| {
            eprintln!("Error parsing config file '{}': {}", config_path.display(), e);
            std::process::exit(1);
        });

        let solver_name = scene
            .simulation
            .solver
            .as_deref()
            .unwrap_or(&cli.solver);
        let total_time = scene.simulation.total_time.unwrap_or(cli.time);
        let frame_interval = scene.simulation.frame_interval.unwrap_or(cli.frame_interval);

        if cli.dry_run {
            println!("Config validated successfully.");
            println!("  Solver:         {}", solver_name);
            println!("  Total time:     {:.4} s", total_time);
            println!("  Frame interval: {}", frame_interval);

            let sph_cfg = sph_config_from_scene(&scene);
            let sph_state = sph_state_from_scene(&scene, &sph_cfg);
            println!("  Fluid particles:    {}", sph_state.fluid_count());
            println!("  Boundary particles: {}", sph_state.boundary.len());
            println!("  Particle spacing:   {:.6}", sph_cfg.particle_spacing);
            println!("  Smoothing length:   {:.6}", sph_cfg.smoothing_length);
            return;
        }

        match solver_name {
            "wcsph" => {
                let sph_cfg = sph_config_from_scene(&scene);
                let mut sph_state = sph_state_from_scene(&scene, &sph_cfg);
                let mut solver = WcsphSolver::with_kernel(sph_cfg, WendlandC2);
                run_sph_simulation(
                    &mut solver,
                    &mut sph_state,
                    total_time,
                    frame_interval,
                    &cli.output,
                );
            }
            "dfsph" => {
                let sph_cfg = sph_config_from_scene(&scene);
                let mut sph_state = sph_state_from_scene(&scene, &sph_cfg);
                let mut solver = DfsphSolver::with_kernel(sph_cfg, WendlandC2);
                run_sph_simulation(
                    &mut solver,
                    &mut sph_state,
                    total_time,
                    frame_interval,
                    &cli.output,
                );
            }
            "eulerian" | "mpm" | "particles" => {
                eprintln!(
                    "Solver '{}' is available but not yet wired into the CLI config loader.",
                    solver_name
                );
                eprintln!("Use --info to see available solvers.");
                std::process::exit(1);
            }
            other => {
                eprintln!("Unknown solver: '{}'", other);
                eprintln!("Use --info to see available solvers.");
                std::process::exit(1);
            }
        }
    } else {
        // No config file -- run default demo
        if cli.dry_run {
            println!("No config file provided. Dry run with default dam break demo.");
            println!("  Solver: wcsph");
            println!("  Time:   {:.4} s", cli.time);
            return;
        }

        match cli.solver.as_str() {
            "wcsph" => run_default_demo(&cli),
            other => {
                eprintln!(
                    "Solver '{}' requires a --config file. Only 'wcsph' has a built-in demo.",
                    other
                );
                std::process::exit(1);
            }
        }
    }
}
