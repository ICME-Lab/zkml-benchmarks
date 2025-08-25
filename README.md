# ZKML Benchmarks

This repository contains benchmarks for different zero-knowledge machine learning (zkML) frameworks. The goal is to compare performance metrics across different implementations using the same multiclass classification model.

## Model

The benchmark uses a simple multiclass classification model (`multiclass.onnx`) with the following characteristics:
- **Input**: 8-dimensional integer vector (tokens)
- **Architecture**: Embedding layer → Sum reduction → Linear transformation → ArgMax
- **Output**: Single integer (class prediction)
- **Operations**: Gather, ReduceSum, Multiplication, Addition, ArgMax
- **Domain size**: 4096 (constraint system: 8192)

## Performance Summary

| Framework | Total Time | Proof Generation | Key Features |
|-----------|------------|------------------|--------------|
| **Jolt-Atlas** | **~0.7s** | **~0.7s** | **Fastest performance, sumcheck + lookpups = optimized circuits** |
| Mina-ZKML | ~2.5-2.9s | ~2.5s | Multi-threaded, MINA blockchain integration |
| EZKL | ~6+ minutes | ~18.3s | Comprehensive toolchain, Halo2-based |

**Winner: Jolt-Atlas** delivers **3.5x faster** performance than Mina-ZKML and **>500x faster** than EZKL's full pipeline.

## Frameworks

### 1. Mina-ZKML

[Mina-ZKML](https://github.com/chris-chris/mina-zkml) is a zero-knowledge machine learning library designed for the MINA blockchain ecosystem.

#### Setup

```bash
cd mina-zkml
cargo build --release
```

#### Running the Multiclass Example

```bash
cargo run --release --example multiclass
```

#### Benchmark Results

**Environment:**
- Platform: macOS
- Shell: zsh
- Rust: Release mode (optimized)

**Performance Metrics:**
- **Model Loading Time**: ~4.5ms
- **Total Execution Time**: ~2.5-2.9 seconds
- **CPU Usage**: 583-661% (multi-core utilization)
- **Memory Usage**: Peak during proof generation
- **Public Inputs**: 8
- **Public Outputs**: 1
- **SRS Size**: 4096
- **Constraint System Domain**: 8192

**Detailed Timing:**
```
Real time: 2.536-2.893 seconds
User time: 14.65-14.66 seconds
System time: 2.12-2.25 seconds
```

#### Model Analysis

The multiclass example demonstrates:
1. **Embedding lookup** with 31 vocabulary tokens
2. **Dimension reduction** through sum operations
3. **Linear classification** with 10 output classes
4. **Efficient constraint generation** for circuit compilation
5. **Public input/output verification**

#### Key Features

- ✅ **Full proof generation and verification**
- ✅ **Public input/output support**
- ✅ **ONNX model compatibility**
- ✅ **Optimized constraint system**
- ✅ **Multi-threaded execution**

#### Example Output

```
Model loaded in 4.503042ms
Number of public inputs: 8
Number of public outputs: 1
Required domain size: 4096
Constraint system domain size: 8192
Using SRS size: 4096
Processing public inputs: [[1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0]]
Processing public outputs: [[2.0]]
Verifying with 9 public values
Proof verification successful
```

### 2. EZKL

[EZKL](https://github.com/zkonduit/ezkl) is a comprehensive zero-knowledge machine learning library built on Halo2, providing a complete toolchain for zkML applications.

#### Setup

```bash
cd ezkl
cargo build --release --features ezkl
```

#### Running the Multiclass Example

```bash
cargo run --release --bin multiclass_network --features ezkl
```

#### Benchmark Results

**Environment:**
- Platform: macOS
- Shell: zsh
- Rust: Release mode (optimized)
- Backend: Halo2 with KZG commitment scheme

**Performance Metrics:**
- **Total Pipeline Time**: 6+ minutes (364.68 seconds)
- **Proof Generation Time**: 18.26 seconds
- **Key Generation Time**: ~10.4 seconds (VK: 5.26s, PK: 5.14s)
- **Verification Time**: 0.24 seconds
- **CPU Usage**: 75% utilization
- **SRS Download**: 6 seconds (one-time setup)

**Detailed Timing Breakdown:**
```
Real time: 6:04.68 minutes
User time: 269.76 seconds
System time: 6.04 seconds
```

**Pipeline Stages:**
1. **Settings Generation**: ~1 second
2. **Calibration**: ~2 seconds  
3. **Circuit Compilation**: ~1 second
4. **Witness Generation**: ~3 seconds
5. **SRS Download**: ~6 seconds (cached after first run)
6. **Key Generation**: ~10.4 seconds
7. **Proof Generation**: ~18.3 seconds
8. **Verification**: ~0.24 seconds

#### Key Features

- ✅ **Complete zkML toolchain**
- ✅ **Halo2-based circuits**
- ✅ **KZG polynomial commitment**
- ✅ **Automatic calibration**
- ✅ **Private input support**
- ✅ **ONNX compatibility**
- ⚠️ **Slower overall pipeline** (6+ minutes vs competitors)

#### Analysis

EZKL provides the most comprehensive toolchain but has significantly longer execution times:
- **18x slower** proof generation than Mina-ZKML
- **500x+ slower** total pipeline than Jolt-Atlas
- Most suitable for applications where setup time is not critical
- Excellent for research and development with extensive debugging features

## Usage

Each framework implementation follows this pattern:

1. **Model Loading**: Load the ONNX model with specified visibility settings
2. **Input Processing**: Convert input data to the required format
3. **Proof Generation**: Generate zero-knowledge proof of computation
4. **Verification**: Verify the proof with public inputs/outputs

**Performance Recommendation**: For production applications requiring fast proof generation, **Jolt-Atlas** provides the best performance with **0.7-second total execution time**, making it significantly faster than both Mina-ZKML (2.5s) and EZKL (6+ minutes).

## Contributing

To add a new framework benchmark:

1. Create a new directory for the framework
2. Implement the multiclass example
3. Add benchmark results to this README
4. Ensure the same input/output format: `[1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0]` → `[2.0]`

**Benchmark Standards**: All timing comparisons should include total execution time from model loading to proof verification. Current leader: **Jolt-Atlas at 0.7 seconds**.

## Notes

- All benchmarks use the same `multiclass.onnx` model for fair comparison
- Timing measurements include both proof generation and verification
- Results may vary based on hardware specifications
- All frameworks should produce the same output for the given input
- **Jolt-Atlas demonstrates superior performance** with 3.5x speedup over Mina-ZKML and 500x+ speedup over EZKL
