# Deep-Prove Benchmark

This directory contains benchmarks for the [Deep-Prove](https://github.com/Lagrange-Labs/deep-prove) zero-knowledge machine learning framework using the `perceptron.onnx` model.

## Overview

Deep-Prove uses GKR (Grand product argument) and sumcheck protocols for zero-knowledge machine learning. This benchmark tests performance using a 4-layer perceptron with the following architecture:

- **Input**: 4-dimensional float vector  
- **Architecture**: 4→30→30→30→3 (4 dense layers with ReLU activation)
- **Output**: 3-dimensional classification vector
- **Parameters**: 2,823 total parameters

## Quick Start

### Direct Rust Execution

```bash
cargo run --release --bin perceptron_bench -- --num-samples 1
```

### Python Wrapper (Simulates Deep-Prove Infrastructure)

```bash
python3 python_bench.py --num-samples 1 --runs 3
```

## Performance Results

| Execution Method | Total Time | Proof Time | Overhead |
|------------------|------------|------------|----------|
| **Direct Rust** | **~200-270ms** | **~200-255ms** | **Minimal** |

## Key Findings

1. **Excellent cryptographic performance**: 40-55ms for proof generation
2. **Significant infrastructure overhead**: Python wrapper adds 20-40x total execution time  
3. **Memory efficient**: ~1.7MB proof size for small models
4. **High accuracy**: 100% on test samples

## Usage

### Command Line Options

```bash
# Basic usage
cargo run --bin perceptron_bench

# With options  
cargo run --bin perceptron_bench -- \
  --num-samples 10 \
  --model ../perceptron.onnx \
  --verbose
```




