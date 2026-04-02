# Nebula

A framework for scientific computing across diverse hardware platforms, with deep optimizations for AWS Silicon (Graviton, Trainium, Inferentia) and Apple Silicon.

## Overview

Nebula provides a unified programming model for hardware-aware scientific computing. Write once, run efficiently on any supported target — from ARM-based servers to ML accelerators to FPGAs. The framework handles hardware detection, backend selection, and target-specific code generation automatically.

## Supported Hardware

| Platform | Targets |
|---|---|
| **AWS Graviton** | Graviton 1–4, Graviton 3E (HPC/networking) |
| **AWS Trainium** | Trn1 (v1), Trn2 (v2) |
| **AWS Inferentia** | Inf1 (v1), Inf2 (v2) |
| **AWS FPGA** | F1 instances (single, dual, 8-FPGA) |
| **Apple Silicon** | M1/M2/M3/M4 series (Pro/Max/Ultra variants) |
| **NVIDIA** | PTX-to-Neuron transpilation for Trainium/Inferentia |

## Project Structure

```
src/
├── core/              # Device abstraction, capability detection, kernel API
│   └── lowlevel/      # Low-level operation interfaces
├── backends/          # Per-target implementations
│   ├── graviton.py    # Graviton 1–4 with SVE/SVE2 optimizations
│   ├── trainium*.py   # Trainium v1/v2
│   ├── inferentia*.py # Inferentia v1/v2
│   ├── fpga.py        # F1 FPGA
│   ├── apple_silicon.py
│   ├── asmbackend/    # ARM/x86 assembly code generation
│   └── cbackend/      # C/C++ code generation and compilation
├── domains/           # Domain-specific libraries
│   └── genomics.py
└── transpiler/
    ├── ptx/           # NVIDIA PTX parser
    └── neuron/        # AWS Neuron IR generator
tests/
docs/
examples/
```

## Installation

```bash
git clone https://github.com/scttfrdmn/nebula.git
cd nebula
pip install -e .
```

## Quick Start

```python
import nebula

# Automatic hardware selection
device = nebula.create_optimal_device(workload_type="inference", precision="bf16")

# Context manager API — target specific hardware
with nebula.graviton4() as device:
    result = compute(device, data)

with nebula.device("aws.trainium", version=2):
    trained_model = train(model, dataset)

with nebula.inferentia(version=2):
    predictions = infer(model, inputs)

with nebula.m3_max():
    result = compute(device, data)

# Low-level backends
with nebula.use_assembly_backend():
    result = vector_operation(data)

with nebula.use_c_backend():
    result = matrix_operation(data)
```

## PTX-to-Neuron Transpilation

Convert NVIDIA CUDA kernels to run on AWS ML accelerators:

```python
from nebula.transpiler import transpile_ptx_to_neuron

neuron_module = transpile_ptx_to_neuron(
    ptx_file="kernel.ptx",
    target="inferentia2",
    optimization_level=2
)
neuron_module.save("kernel_inferentia.neuron")
```

## Graviton Version-Specific Optimizations

```python
import nebula

with nebula.graviton3e() as device:
    # 256-bit SVE, 35% higher vector performance, 200 Gbps networking
    device.optimize_for_hpc(hpc_type="mpi")

with nebula.graviton4() as device:
    # 512-bit SVE2, FP8, confidential computing
    device.enable_confidential_computing()
```

## Domain Libraries

```python
import nebula.domains.genomics as ng

sequences = ng.read_fastq("samples.fastq")
reference = ng.read_fasta("reference.fa")
alignments = ng.align(sequences, reference)
variants = ng.call_variants(alignments)
```

## Documentation

- [Language Design](docs/nebula-language-design.md)
- [Pluggable Backend Architecture](docs/nebula-pluggable-backend.md)
- [Practical Usage](docs/nebula-practical-usage.md)
- [BLAS Implementation](docs/nebula-blas-implementation.md)
- [Low-level Backend Architecture](docs/low-level-backend-architecture.md)
- [Assembly Backend Guide](docs/assembly-backend-guide.md)
- [C Backend Guide](docs/c-backend-guide.md)
- [AWS Graviton Guide](docs/aws-graviton-guide.md)
- [Apple Silicon Guide](docs/apple-silicon-guide.md)

## Status

Early alpha. API subject to change. Not yet published to PyPI.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
