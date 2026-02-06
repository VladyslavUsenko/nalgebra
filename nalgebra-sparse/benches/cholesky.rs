use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use nalgebra_sparse::coo::CooMatrix;
use nalgebra_sparse::csc::CscMatrix;
use nalgebra_sparse::factorization::{CscCholesky, SimplicialLLT, SimplicialLDLT};
use nalgebra_sparse::factorization::ordering::{NaturalOrdering, AmdOrdering};
use rand::prelude::*;

fn generate_spd_matrix(n: usize, density: f64) -> CscMatrix<f64> {
    let mut rng = StdRng::seed_from_u64(42);
    let mut coo = CooMatrix::new(n, n);
    
    // Generate a random sparse matrix A
    let nnz = (n as f64 * n as f64 * density) as usize;
    for _ in 0..nnz {
        let i = rng.random_range(0..n);
        let j = rng.random_range(0..n);
        let val = rng.random_range(-1.0..1.0);
        coo.push(i, j, val);
    }
    
    let a: CscMatrix<f64> = CscMatrix::from(&coo);
    let at_a = &a.transpose() * &a;
    
    let mut coo_at_a = CooMatrix::from(&at_a);
    for i in 0..n {
        coo_at_a.push(i, i, n as f64);
    }
    CscMatrix::from(&coo_at_a)
}

fn bench_cholesky(c: &mut Criterion) {
    let mut group = c.benchmark_group("Sparse Cholesky");
    group.sample_size(10);
    group.measurement_time(std::time::Duration::from_secs(10));
    
    for n in [500, 1000, 5000].iter() {
        let density = 5.0 / (*n as f64);
        let matrix = generate_spd_matrix(*n, density);
        
        println!(
            "Matrix N={}: NNZ={}, Density={:.6}",
            n,
            matrix.nnz(),
            matrix.nnz() as f64 / (*n as f64 * *n as f64)
        );
        
        group.bench_with_input(BenchmarkId::new("CscCholesky", n), n, |b, _| {
            b.iter(|| {
                let _ = CscCholesky::factor(&matrix).unwrap();
            })
        });
        
        group.bench_with_input(BenchmarkId::new("SimplicialLLT (Natural)", n), n, |b, _| {
            let mut llt = SimplicialLLT::<f64, NaturalOrdering>::new();
            b.iter(|| {
                llt.compute(&matrix);
            })
        });

        group.bench_with_input(BenchmarkId::new("SimplicialLDLT (Natural)", n), n, |b, _| {
            let mut ldlt = SimplicialLDLT::<f64, NaturalOrdering>::new();
            b.iter(|| {
                ldlt.compute(&matrix);
            })
        });

        group.bench_with_input(BenchmarkId::new("SimplicialLLT (AMD)", n), n, |b, _| {
            let mut llt = SimplicialLLT::<f64, AmdOrdering>::new();
            b.iter(|| {
                llt.compute(&matrix);
            })
        });

        group.bench_with_input(BenchmarkId::new("SimplicialLDLT (AMD)", n), n, |b, _| {
            let mut ldlt = SimplicialLDLT::<f64, AmdOrdering>::new();
            b.iter(|| {
                ldlt.compute(&matrix);
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_cholesky);
criterion_main!(benches);
