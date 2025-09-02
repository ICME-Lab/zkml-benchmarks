use anyhow::Result;
use ff_ext::GoldilocksExt2;
use mpcs::{Basefold, BasefoldRSParams, Hasher};
use serde::{Deserialize, Serialize};
use zkml::{
    default_transcript,
    model::Model,
    quantization::{AbsoluteMax, ModelMetadata},
    verify, Context, Element, FloatOnnxLoader, Prover,
};

pub type F = GoldilocksExt2;
pub type Pcs<E> = Basefold<E, BasefoldRSParams<Hasher>>;

#[cfg(feature = "blake")]
type Transcript = transcript::blake::BlakeTranscript;

#[cfg(not(feature = "blake"))]
type Transcript = transcript::basic::BasicTranscript<F>;

pub fn new_transcript() -> Transcript {
    #[cfg(feature = "blake")]
    {
        use transcript::blake::BlakeTranscript;
        BlakeTranscript::new(b"perceptron_bench")
    }
    #[cfg(not(feature = "blake"))]
    {
        default_transcript()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkInput {
    pub input_data: Vec<Vec<f32>>,
    pub output_data: Vec<Vec<f32>>,
}

impl BenchmarkInput {
    /// Create sample data for perceptron (4 inputs, 3 outputs)
    pub fn create_perceptron_samples(num_samples: usize) -> Self {
        let mut input_data = Vec::new();
        let mut output_data = Vec::new();

        for i in 0..num_samples {
            // Create a sample input vector of size 4 (matches perceptron.onnx)
            let input = vec![
                0.5 + (i as f32 * 0.1) % 1.0,
                -0.3 + (i as f32 * 0.05) % 0.8,
                0.8 - (i as f32 * 0.02) % 0.6,
                -0.2 + (i as f32 * 0.03) % 0.5,
            ];

            // Create expected output (3 outputs after ReLU)
            // These are dummy outputs for benchmark purposes
            let output = vec![
                (input[0] + input[1]).max(0.0),
                (input[2] + input[3]).max(0.0),
                (input[0] * input[2] + input[1] * input[3]).max(0.0),
            ];

            input_data.push(input);
            output_data.push(output);
        }

        Self {
            input_data,
            output_data,
        }
    }

    pub fn to_elements(&self, md: &ModelMetadata) -> (Vec<Vec<Element>>, Vec<Vec<Element>>) {
        let input_sf = md.input.first().unwrap();
        let inputs = self
            .input_data
            .iter()
            .map(|input| input.iter().map(|e| input_sf.quantize(e)).collect())
            .collect();

        let output_sf = *md.output_scaling_factor().first().unwrap();
        let outputs = self
            .output_data
            .iter()
            .map(|output| output.iter().map(|e| output_sf.quantize(e)).collect())
            .collect();

        (inputs, outputs)
    }
}

pub fn parse_model(model_data: &[u8]) -> Result<(Model<Element>, ModelMetadata)> {
    FloatOnnxLoader::from_bytes_with_scaling_strategy(model_data, AbsoluteMax::new())
        .with_keep_float(true)
        .build()
}

pub fn run_perceptron_benchmark(
    model_data: &[u8],
    input_samples: &BenchmarkInput,
    generate_proof: bool,
) -> Result<Vec<BenchmarkResult>> {
    let (model, md) = parse_model(model_data)?;
    let (inputs, expected_outputs) = input_samples.to_elements(&md);

    let ctx = if generate_proof {
        Some(Context::<F, Pcs<F>>::generate(&model, None, None)?)
    } else {
        None
    };

    let mut results = Vec::new();

    for (i, (input, expected_output)) in inputs.into_iter().zip(expected_outputs).enumerate() {
        let start_time = std::time::Instant::now();

        // Run inference
        let input_tensor = model.load_input_flat(vec![input])?;
        let trace = model.run(&input_tensor)?;
        let inference_time = start_time.elapsed();

        // Check output accuracy
        let output = trace.outputs()?[0];
        let accuracy = argmax_compare(&expected_output, output.get_data());

        let mut proof_time = None;
        let mut verify_time = None;
        let mut proof_size = None;

        if generate_proof {
            // Generate proof
            let proof_start = std::time::Instant::now();
            let io = trace.to_verifier_io();
            let mut prover_transcript = new_transcript();
            let prover = Prover::<_, _, _>::new(ctx.as_ref().unwrap(), &mut prover_transcript);
            let proof = prover.prove(trace)?;
            proof_time = Some(proof_start.elapsed());

            // Calculate proof size
            let proof_bytes = rmp_serde::to_vec_named(&proof)?;
            proof_size = Some(proof_bytes.len());

            // Verify proof
            let verify_start = std::time::Instant::now();
            let mut verifier_transcript = new_transcript();
            verify::<_, _, _>(
                ctx.as_ref().unwrap().clone(),
                proof,
                io,
                &mut verifier_transcript,
            )?;
            verify_time = Some(verify_start.elapsed());
        }

        results.push(BenchmarkResult {
            sample_index: i,
            accuracy,
            inference_time,
            proof_time,
            verify_time,
            proof_size,
        });
    }

    Ok(results)
}

#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub sample_index: usize,
    pub accuracy: usize,
    pub inference_time: std::time::Duration,
    pub proof_time: Option<std::time::Duration>,
    pub verify_time: Option<std::time::Duration>,
    pub proof_size: Option<usize>,
}

impl BenchmarkResult {
    pub fn total_time(&self) -> std::time::Duration {
        let mut total = self.inference_time;
        if let Some(proof_time) = self.proof_time {
            total += proof_time;
        }
        if let Some(verify_time) = self.verify_time {
            total += verify_time;
        }
        total
    }
}

pub fn argmax_compare<A: PartialOrd, B: PartialOrd>(
    given_output: &[A],
    computed_output: &[B],
) -> usize {
    let compare_size = std::cmp::min(given_output.len(), computed_output.len());
    let a_max = argmax(&given_output[..compare_size]);
    let b_max = argmax(&computed_output[..compare_size]);
    if a_max == b_max {
        1
    } else {
        0
    }
}

pub fn argmax<T: PartialOrd>(slice: &[T]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

pub fn calculate_average_accuracy(results: &[BenchmarkResult]) -> f32 {
    if results.is_empty() {
        return 0.0;
    }
    let sum: usize = results.iter().map(|r| r.accuracy).sum();
    sum as f32 / results.len() as f32
}
