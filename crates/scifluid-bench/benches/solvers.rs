use criterion::{criterion_group, criterion_main, Criterion, BenchmarkId};
use scifluid_bench::random_positions;
use scifluid_core::{SmoothingKernel, SpatialIndex, Vec3};
use scifluid_kernels::WendlandC2;
use scifluid_spatial::UniformGrid;

fn bench_spatial_hash_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("spatial_hash_build");
    for &n in &[1_000, 10_000, 100_000] {
        let positions = random_positions(n, 42);
        let mut grid = UniformGrid::new(0.05);
        group.bench_with_input(BenchmarkId::from_parameter(n), &positions, |b, pos| {
            b.iter(|| grid.build(pos));
        });
    }
    group.finish();
}

fn bench_spatial_hash_query(c: &mut Criterion) {
    let n = 10_000;
    let positions = random_positions(n, 42);
    let radius = 0.05;
    let mut grid = UniformGrid::new(radius);
    grid.build(&positions);

    c.bench_function("spatial_hash_query_10k", |b| {
        let mut result = Vec::new();
        b.iter(|| {
            for i in 0..100 {
                result.clear();
                grid.query_radius(&positions, positions[i], radius, &mut result);
            }
        });
    });
}

fn bench_kernel_eval(c: &mut Criterion) {
    let kernel = WendlandC2;
    let h = 0.1_f64;
    let positions: Vec<Vec3<f64>> = (0..1000)
        .map(|i| Vec3::new(i as f64 * 0.001, 0.0, 0.0))
        .collect();

    c.bench_function("wendland_c2_eval_1000", |b| {
        b.iter(|| {
            let mut sum = 0.0_f64;
            for p in &positions {
                sum += kernel.w(*p, h);
            }
            sum
        });
    });
}

fn bench_neighbor_lists(c: &mut Criterion) {
    let n = 10_000;
    let positions = random_positions(n, 42);
    let radius = 0.05;
    let mut grid = UniformGrid::new(radius);
    grid.build(&positions);

    c.bench_function("neighbor_lists_10k", |b| {
        b.iter(|| grid.build_neighbor_lists(&positions, radius));
    });
}

criterion_group!(
    benches,
    bench_spatial_hash_build,
    bench_spatial_hash_query,
    bench_kernel_eval,
    bench_neighbor_lists,
);
criterion_main!(benches);
