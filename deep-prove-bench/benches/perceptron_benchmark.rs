use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use deep_prove_bench::{run_perceptron_benchmark, BenchmarkInput};
use std::time::Duration;

fn perceptron_benchmark(c: &mut Criterion) {
    // Load the perceptron model
    let model_data =
        std::fs::read("../perceptron.onnx").expect("Failed to read perceptron.onnx model");

    let mut group = c.benchmark_group("deep-prove-perceptron");
    group.measurement_time(Duration::from_secs(60));
    group.sample_size(10);

    // Benchmark inference only
    for samples in [1, 3, 5].iter() {
        let input_samples = BenchmarkInput::create_perceptron_samples(*samples);

        group.bench_with_input(
            BenchmarkId::new("inference_only", samples),
            samples,
            |b, &_samples| {
                b.iter(|| {
                    run_perceptron_benchmark(&model_data, &input_samples, false)
                        .expect("Benchmark failed")
                });
            },
        );
    }

    // Benchmark full proof generation (fewer samples due to time)
    for samples in [1, 2].iter() {
        let input_samples = BenchmarkInput::create_perceptron_samples(*samples);

        group.bench_with_input(
            BenchmarkId::new("full_proof", samples),
            samples,
            |b, &_samples| {
                b.iter(|| {
                    run_perceptron_benchmark(&model_data, &input_samples, true)
                        .expect("Benchmark failed")
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, perceptron_benchmark);
criterion_main!(benches);
