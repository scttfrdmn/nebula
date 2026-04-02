# Nebula

[![CI](https://github.com/scttfrdmn/nebula/actions/workflows/ci.yml/badge.svg)](https://github.com/scttfrdmn/nebula/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://python.org)

A scientific computing framework with hardware-aware dispatch across AWS Silicon (Graviton,
Trainium, Inferentia), Apple Silicon, NVIDIA, and FPGA — unified API, automatic backend
selection.

## The Core Abstraction

Write hardware-agnostic code. Nebula selects and dispatches to the right backend:

```python
import nebula

# Automatic: Nebula selects optimal hardware for your workload
device = nebula.create_optimal_device(workload_type="inference", precision="bf16")

# Explicit: context manager targets specific hardware
with nebula.graviton4():
    result = compute(data)

with nebula.device("aws.trainium", version=2):
    trained_model = train(model, dataset)

with nebula.m3_max():
    result = compute(data)
```

## Supported Hardware

| Platform | Versions |
|----------|----------|
| **AWS Graviton** | 1, 2, 3, 3E (SVE/HPC), 4 (SVE2/FP8) |
| **AWS Trainium** | v1 (trn1), v2 (trn2) |
| **AWS Inferentia** | v1 (inf1), v2 (inf2) |
| **AWS FPGA** | F1 instances |
| **Apple Silicon** | M1–M4 (Pro/Max/Ultra variants) |
| **NVIDIA** | Tile IR backend (v0.3.0+) |

## Installation

```bash
git clone https://github.com/scttfrdmn/nebula.git
cd nebula
pip install -e ".[dev]"
```

## Quick Start

```python
import nebula

# Graviton 4 — 512-bit SVE2, FP8, confidential computing
with nebula.graviton4() as device:
    device.enable_confidential_computing()
    result = compute(data)

# Graviton 3E — 35% higher vector perf, 200 Gbps networking
with nebula.graviton3e() as device:
    device.optimize_for_hpc(hpc_type="mpi")

# Trainium v2 training
with nebula.trainium(version=2):
    trained_model = train(model, dataset)

# Inferentia v2 inference
with nebula.inferentia(version=2):
    predictions = infer(model, inputs)
```

## Direction: Tile-Native Programming (v0.2.0+)

Nebula is evolving toward a tile-based programming model — the same abstraction that CUDA Tile
and AWS NKI have independently converged on. Write tile kernels once, run them on NVIDIA GPUs,
Trainium, or any other backend:

```python
@nebula.tile_kernel
def fused_attention(Q, K, V, output):
    bid = nebula.block_id(0)
    q_tile = nebula.load(Q, index=(bid,), shape=(128, 64))
    k_tile = nebula.load(K, index=(bid,), shape=(128, 64))
    scores  = nebula.matmul(q_tile, nebula.transpose(k_tile))
    weights = nebula.softmax(scores, axis=-1)
    nebula.store(output, index=(bid,), tile=nebula.matmul(weights, nebula.load(V, index=(bid,), shape=(128, 64))))

# Runs on any hardware — backend handles thread/systolic mapping
with nebula.device("auto", workload_type="inference"):
    nebula.launch(fused_attention, grid=(seq_len // 128,), args=(Q, K, V, out))
```

See [CLAUDE.md](CLAUDE.md) for the full architecture and roadmap.

## Documentation

- [AWS Graviton Guide](docs/aws-graviton-guide.md)
- [Apple Silicon Guide](docs/apple-silicon-guide.md)
- [Pluggable Backend Architecture](docs/nebula-pluggable-backend.md)
- [Practical Usage](docs/nebula-practical-usage.md)
- [Low-Level Backend Architecture](docs/low-level-backend-architecture.md)
- [Assembly Backend Guide](docs/assembly-backend-guide.md)
- [C/C++ Backend Guide](docs/c-backend-guide.md)

## Status

Early alpha (v0.1.0). API subject to change. Not yet published to PyPI.

See the [Changelog](CHANGELOG.md) and [GitHub Issues](https://github.com/scttfrdmn/nebula/issues)
for current development status.

## License

Apache License 2.0 — Copyright 2026 Scott Friedman. See [LICENSE](LICENSE).
