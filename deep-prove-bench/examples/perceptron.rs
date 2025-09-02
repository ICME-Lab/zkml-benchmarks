use anyhow::Result;
use deep_prove_bench::{run_perceptron_benchmark, BenchmarkInput};
use std::time::Instant;

fn main() -> Result<()> {
    // Initialize logging
    tracing_subscriber::fmt::init();

    println!("🚀 Deep-Prove Perceptron Benchmark");
    println!("===================================");

    // Load the perceptron model
    let model_path = "../perceptron.onnx";
    let model_data = std::fs::read(model_path)
        .map_err(|e| anyhow::anyhow!("Failed to read model from {}: {}", model_path, e))?;

    println!(
        "📁 Loaded model: {} ({} bytes)",
        model_path,
        model_data.len()
    );

    // Create test samples
    let num_samples = 5;
    let input_samples = BenchmarkInput::create_perceptron_samples(num_samples);
    println!("🔢 Created {} test samples", num_samples);

    // Print sample input structure
    if let Some(first_input) = input_samples.input_data.first() {
        println!("📊 Input dimensions: {} features", first_input.len());
    }
    if let Some(first_output) = input_samples.output_data.first() {
        println!("📊 Output dimensions: {} outputs", first_output.len());
    }

    println!("\n⏱️  Running inference-only benchmark...");
    let start_time = Instant::now();
    let inference_results = run_perceptron_benchmark(&model_data, &input_samples, false)?;
    let inference_total_time = start_time.elapsed();

    // Print inference results
    let avg_accuracy = deep_prove_bench::calculate_average_accuracy(&inference_results);
    println!("✅ Inference Results:");
    println!("   • Average accuracy: {:.2}%", avg_accuracy * 100.0);
    println!("   • Total time: {:?}", inference_total_time);
    println!(
        "   • Average time per sample: {:?}",
        inference_total_time / num_samples as u32
    );

    for (i, result) in inference_results.iter().enumerate() {
        println!(
            "   • Sample {}: accuracy={}, time={:?}",
            i + 1,
            if result.accuracy > 0 { "✓" } else { "✗" },
            result.inference_time
        );
    }

    println!("\n🔐 Running full proof generation benchmark...");
    let start_time = Instant::now();
    let proof_results = run_perceptron_benchmark(&model_data, &input_samples, true)?;
    let total_time = start_time.elapsed();

    // Print proof results
    let avg_accuracy = deep_prove_bench::calculate_average_accuracy(&proof_results);
    println!("✅ Proof Generation Results:");
    println!("   • Average accuracy: {:.2}%", avg_accuracy * 100.0);
    println!("   • Total time: {:?}", total_time);
    println!(
        "   • Average time per sample: {:?}",
        total_time / num_samples as u32
    );

    // Calculate average times
    let avg_inference_time: f64 = proof_results
        .iter()
        .map(|r| r.inference_time.as_nanos() as f64)
        .sum::<f64>()
        / proof_results.len() as f64;

    let avg_proof_time: f64 = proof_results
        .iter()
        .filter_map(|r| r.proof_time.map(|t| t.as_nanos() as f64))
        .sum::<f64>()
        / proof_results.len() as f64;

    let avg_verify_time: f64 = proof_results
        .iter()
        .filter_map(|r| r.verify_time.map(|t| t.as_nanos() as f64))
        .sum::<f64>()
        / proof_results.len() as f64;

    println!(
        "   • Average inference time: {:.2}ms",
        avg_inference_time / 1_000_000.0
    );
    println!(
        "   • Average proof time: {:.2}ms",
        avg_proof_time / 1_000_000.0
    );
    println!(
        "   • Average verify time: {:.2}ms",
        avg_verify_time / 1_000_000.0
    );

    // Calculate average proof size
    if let Some(avg_proof_size) = proof_results
        .iter()
        .filter_map(|r| r.proof_size)
        .map(|s| s as f64)
        .sum::<f64>()
        .checked_div(proof_results.len() as f64)
    {
        println!("   • Average proof size: {:.2} KB", avg_proof_size / 1024.0);
    }

    println!("\n📊 Detailed Results:");
    for (i, result) in proof_results.iter().enumerate() {
        println!(
            "   Sample {}: accuracy={}, total_time={:?}",
            i + 1,
            if result.accuracy > 0 { "✓" } else { "✗" },
            result.total_time()
        );
        if let Some(proof_size) = result.proof_size {
            println!("     └─ proof_size: {:.2} KB", proof_size as f64 / 1024.0);
        }
    }

    Ok(())
}
