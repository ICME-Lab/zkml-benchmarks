use std::process::Command;

/// Example demonstrating how to use ezkl to prove and verify a multiclass neural network
/// This replicates the functionality from the integration test for the multiclass model
pub fn run_multiclass_example() -> Result<(), Box<dyn std::error::Error>> {
    println!("🚀 Starting ezkl multiclass network example...");

    // Set up paths relative to the multiclass onnx example
    let model_path = "../multiclass.onnx";
    let input_path = "../input.json";
    let settings_path = "multiclass_settings.json";
    let witness_path = "multiclass_witness.json";
    let compiled_circuit_path = "multiclass_model.compiled";
    let pk_path = "multiclass_pk.key";
    let vk_path = "multiclass_vk.key";
    let proof_path = "multiclass_proof.json";
    let srs_path = "multiclass_kzg.srs";

    // Verify that the required files exist
    if !std::path::Path::new(model_path).exists() {
        return Err(format!("Model file not found: {}", model_path).into());
    }
    if !std::path::Path::new(input_path).exists() {
        return Err(format!("Input file not found: {}", input_path).into());
    }

    println!("✅ Found model and input files");

    // Step 1: Generate circuit settings
    println!("🔧 Generating circuit settings...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "gen-settings",
            "-M",
            model_path,
            "-O",
            settings_path,
            "--input-visibility",
            "private",
            "--param-visibility",
            "private",
            "--output-visibility",
            "public",
            "--input-scale",
            "7",
            "--param-scale",
            "7",
            "--scale-rebase-multiplier",
            "1",
            "--logrows",
            "17",
            "--num-inner-cols",
            "2",
            "--commitment",
            "kzg",
        ])
        .status()
        .expect("failed to execute gen-settings");

    if !status.success() {
        return Err("gen-settings command failed".into());
    }
    println!("✅ Generated circuit settings");

    // Step 2: Calibrate settings using the input data
    println!("⚙️  Calibrating settings...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "calibrate-settings",
            "-D",
            input_path,
            "-M",
            model_path,
            "-O",
            settings_path,
            "--target",
            "resources",
            "--lookup-safety-margin",
            "2",
        ])
        .status()
        .expect("failed to execute calibrate-settings");

    if !status.success() {
        return Err("calibrate-settings command failed".into());
    }
    println!("✅ Calibrated settings");

    // Step 3: Compile the circuit
    println!("🔧 Compiling circuit...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "compile-circuit",
            "-M",
            model_path,
            "--compiled-circuit",
            compiled_circuit_path,
            "--settings-path",
            settings_path,
        ])
        .status()
        .expect("failed to execute compile-circuit");

    if !status.success() {
        return Err("compile-circuit command failed".into());
    }
    println!("✅ Compiled circuit");

    // Step 4: Generate witness from the input
    println!("🧮 Generating witness...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "gen-witness",
            "-D",
            input_path,
            "-M",
            compiled_circuit_path,
            "-O",
            witness_path,
        ])
        .status()
        .expect("failed to execute gen-witness");

    if !status.success() {
        return Err("gen-witness command failed".into());
    }
    println!("✅ Generated witness");

    // Step 5: Get SRS (structured reference string) for KZG commitment
    println!("🔑 Downloading SRS...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "get-srs",
            "--srs-path",
            srs_path,
            "--settings-path",
            settings_path,
            "--commitment",
            "kzg",
        ])
        .status()
        .expect("failed to execute get-srs");

    if !status.success() {
        return Err("get-srs command failed".into());
    }
    println!("✅ Downloaded SRS");

    // Step 6: Setup (generate proving and verifying keys)
    println!("🔐 Generating proving and verifying keys...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "setup",
            "-M",
            compiled_circuit_path,
            "--srs-path",
            srs_path,
            "--vk-path",
            vk_path,
            "--pk-path",
            pk_path,
        ])
        .status()
        .expect("failed to execute setup");

    if !status.success() {
        return Err("setup command failed".into());
    }
    println!("✅ Generated proving and verifying keys");

    // Step 7: Generate proof
    println!("🔬 Generating proof...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "prove",
            "-W",
            witness_path,
            "-M",
            compiled_circuit_path,
            "--pk-path",
            pk_path,
            "--proof-path",
            proof_path,
            "--srs-path",
            srs_path,
        ])
        .status()
        .expect("failed to execute prove");

    if !status.success() {
        return Err("prove command failed".into());
    }
    println!("✅ Generated proof");

    // Step 8: Verify proof
    println!("🔍 Verifying proof...");
    let status = Command::new("cargo")
        .args([
            "run",
            "--bin",
            "ezkl",
            "--features",
            "ezkl",
            "--",
            "verify",
            "--proof-path",
            proof_path,
            "--settings-path",
            settings_path,
            "--vk-path",
            vk_path,
            "--srs-path",
            srs_path,
        ])
        .status()
        .expect("failed to execute verify");

    if !status.success() {
        return Err("verify command failed".into());
    }

    println!("🎉 Proof verified successfully!");
    println!("✨ Multiclass neural network proof generation and verification completed!");

    // Clean up temporary files (optional)
    println!("🧹 Cleaning up temporary files...");
    let temp_files = [
        settings_path,
        witness_path,
        compiled_circuit_path,
        pk_path,
        vk_path,
        proof_path,
        srs_path,
    ];

    for file in &temp_files {
        if std::path::Path::new(file).exists() {
            match std::fs::remove_file(file) {
                Ok(_) => println!("   Removed {}", file),
                Err(e) => println!("   Warning: Could not remove {}: {}", file, e),
            }
        }
    }

    println!("✅ Example completed successfully!");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    env_logger::init();

    println!("🔥 EZKL Multiclass Network Example");
    println!("==================================");
    println!("This example demonstrates proving and verifying a multiclass neural network");
    println!("using the same parameters as the integration test.\n");

    // Run the example
    run_multiclass_example()?;

    println!("\n🎊 All done! The multiclass network has been successfully proven and verified.");
    println!("This demonstrates that ezkl can generate zero-knowledge proofs for");
    println!("neural network inference while keeping the model inputs private.");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multiclass_example() {
        // This test runs the full example to ensure it works
        run_multiclass_example().expect("Multiclass example should complete successfully");
    }
}
