use anyhow::Result;
use clap::Parser;
use deep_prove_bench::{calculate_average_accuracy, run_perceptron_benchmark, BenchmarkInput};
use serde_json;
use std::fs::File;
use std::io::Write;
use std::time::Instant;
use timed_core::Output;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the ONNX model file
    #[arg(short, long, default_value = "../perceptron.onnx")]
    model: String,

    /// Number of samples to benchmark
    #[arg(short, long, default_value_t = 10)]
    num_samples: usize,

    /// Skip proof generation (inference only)
    #[arg(short, long)]
    skip_proving: bool,

    /// Output file for results (JSON format)
    #[arg(short, long)]
    output: Option<String>,

    /// Enable verbose logging
    #[arg(short, long)]
    verbose: bool,
}

#[derive(serde::Serialize)]
struct BenchmarkReport {
    framework: String,
    model: String,
    num_samples: usize,
    skip_proving: bool,
    total_time_ms: f64,
    average_time_per_sample_ms: f64,
    average_accuracy: f32,
    average_inference_time_ms: f64,
    average_proof_time_ms: Option<f64>,
    average_verify_time_ms: Option<f64>,
    average_proof_size_kb: Option<f64>,
    samples: Vec<SampleResult>,
}

#[derive(serde::Serialize)]
struct SampleResult {
    index: usize,
    accuracy: usize,
    inference_time_ms: f64,
    proof_time_ms: Option<f64>,
    verify_time_ms: Option<f64>,
    proof_size_kb: Option<f64>,
    total_time_ms: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Initialize logging
    if args.verbose {
        tracing_subscriber::fmt().with_env_filter("debug").init();
    } else {
        tracing_subscriber::fmt().with_env_filter("info").init();
    }

    // Set up timing output
    timed_core::set_output(Output::CSV("deep_prove_timing.csv".to_string()));

    println!("🚀 Deep-Prove Perceptron Benchmark");
    println!("===================================");
    println!("Model: {}", args.model);
    println!("Samples: {}", args.num_samples);
    println!(
        "Mode: {}",
        if args.skip_proving {
            "Inference only"
        } else {
            "Full proof generation"
        }
    );

    // Load the model
    let model_data = std::fs::read(&args.model)
        .map_err(|e| anyhow::anyhow!("Failed to read model from {}: {}", args.model, e))?;

    println!("📁 Loaded model ({} bytes)", model_data.len());

    // Create test samples
    let input_samples = BenchmarkInput::create_perceptron_samples(args.num_samples);
    println!("🔢 Generated {} test samples", args.num_samples);

    // Run benchmark
    println!("\n⏱️  Running benchmark...");
    let start_time = Instant::now();
    let results = run_perceptron_benchmark(&model_data, &input_samples, !args.skip_proving)?;
    let total_time = start_time.elapsed();

    // Calculate statistics
    let avg_accuracy = calculate_average_accuracy(&results);
    let total_time_ms = total_time.as_nanos() as f64 / 1_000_000.0;
    let avg_time_per_sample_ms = total_time_ms / args.num_samples as f64;

    let avg_inference_time_ms = results
        .iter()
        .map(|r| r.inference_time.as_nanos() as f64 / 1_000_000.0)
        .sum::<f64>()
        / results.len() as f64;

    let avg_proof_time_ms = if !args.skip_proving {
        let sum = results
            .iter()
            .filter_map(|r| r.proof_time.map(|t| t.as_nanos() as f64 / 1_000_000.0))
            .sum::<f64>();
        Some(sum / results.len() as f64)
    } else {
        None
    };

    let avg_verify_time_ms = if !args.skip_proving {
        let sum = results
            .iter()
            .filter_map(|r| r.verify_time.map(|t| t.as_nanos() as f64 / 1_000_000.0))
            .sum::<f64>();
        Some(sum / results.len() as f64)
    } else {
        None
    };

    let avg_proof_size_kb = if !args.skip_proving {
        let sum = results
            .iter()
            .filter_map(|r| r.proof_size.map(|s| s as f64 / 1024.0))
            .sum::<f64>();
        Some(sum / results.len() as f64)
    } else {
        None
    };

    // Print results
    println!("\n✅ Benchmark Results:");
    println!("=====================================");
    println!("Framework: Deep-Prove");
    println!("Average accuracy: {:.2}%", avg_accuracy * 100.0);
    println!(
        "Total time: {:.2}ms ({:.2}s)",
        total_time_ms,
        total_time_ms / 1000.0
    );
    println!("Average time per sample: {:.2}ms", avg_time_per_sample_ms);
    println!("Average inference time: {:.2}ms", avg_inference_time_ms);

    if let Some(proof_time) = avg_proof_time_ms {
        println!("Average proof time: {:.2}ms", proof_time);
    }

    if let Some(verify_time) = avg_verify_time_ms {
        println!("Average verify time: {:.2}ms", verify_time);
    }

    if let Some(proof_size) = avg_proof_size_kb {
        println!("Average proof size: {:.2} KB", proof_size);
    }

    // Create detailed results
    let sample_results: Vec<SampleResult> = results
        .iter()
        .map(|r| SampleResult {
            index: r.sample_index,
            accuracy: r.accuracy,
            inference_time_ms: r.inference_time.as_nanos() as f64 / 1_000_000.0,
            proof_time_ms: r.proof_time.map(|t| t.as_nanos() as f64 / 1_000_000.0),
            verify_time_ms: r.verify_time.map(|t| t.as_nanos() as f64 / 1_000_000.0),
            proof_size_kb: r.proof_size.map(|s| s as f64 / 1024.0),
            total_time_ms: r.total_time().as_nanos() as f64 / 1_000_000.0,
        })
        .collect();

    let report = BenchmarkReport {
        framework: "Deep-Prove".to_string(),
        model: args.model.clone(),
        num_samples: args.num_samples,
        skip_proving: args.skip_proving,
        total_time_ms,
        average_time_per_sample_ms: avg_time_per_sample_ms,
        average_accuracy: avg_accuracy,
        average_inference_time_ms: avg_inference_time_ms,
        average_proof_time_ms: avg_proof_time_ms,
        average_verify_time_ms: avg_verify_time_ms,
        average_proof_size_kb: avg_proof_size_kb,
        samples: sample_results,
    };

    // Save results if output file specified
    if let Some(output_path) = args.output {
        let output_json = serde_json::to_string_pretty(&report)?;
        let mut file = File::create(&output_path)?;
        file.write_all(output_json.as_bytes())?;
        println!("\n💾 Results saved to: {}", output_path);
    }

    // Print detailed sample results
    if args.verbose {
        println!("\n📊 Detailed Sample Results:");
        for sample in &report.samples {
            println!(
                "Sample {}: accuracy={}, total_time={:.2}ms",
                sample.index + 1,
                if sample.accuracy > 0 { "✓" } else { "✗" },
                sample.total_time_ms
            );
        }
    }

    Ok(())
}
