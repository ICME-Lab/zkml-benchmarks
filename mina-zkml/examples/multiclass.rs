use mina_zkml::graph::model::{Model, RunArgs, VarVisibility, Visibility};
use mina_zkml::zk::proof::ProverSystem;
use std::collections::HashMap;

fn main() {
    // Create a simple model (perceptron) with public visibility
    let mut variables = HashMap::new();
    variables.insert("batch_size".to_string(), 1);
    let run_args = RunArgs { variables };

    let visibility = VarVisibility {
        input: Visibility::Public,
        output: Visibility::Public,
    };

    let model =
        Model::new("../multiclass.onnx", &run_args, &visibility).expect("Failed to load model");

    // Create prover system
    let prover = ProverSystem::new(&model);

    // Create sample input
    let input = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0]];

    // Generate output and proof
    let prover_output = prover.prove(&input).expect("Failed to create proof");
    let outputs = prover_output.output.expect("Output should be public");

    // Get verifier from prover
    let verifier = prover.verifier();

    // Verify the proof
    let result = verifier
        .verify(&prover_output.proof, Some(&input), Some(&outputs))
        .expect("Failed to verify proof");

    assert!(result, "Proof verification failed");
}
