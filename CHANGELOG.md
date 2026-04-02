# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] — 2026-04-01

### Added

- Device abstraction layer with context manager API (`with nebula.graviton4():`, `with nebula.device("aws.trainium", version=2):`, etc.)
- Capability detection: AWS instance type detection via metadata service, Graviton version from `/proc/cpuinfo` CPU part ID, Apple Silicon via `sysctl hw.model`
- Automatic optimal device selection (`create_optimal_device(workload_type, precision)`)
- Hardware backends: Graviton 1/2/3/3E/4 with SVE/SVE2/BF16/FP8, Trainium v1/v2, Inferentia v1/v2, Apple Silicon M1–M4 (Pro/Max/Ultra variants), F1 FPGA
- Pluggable backend registry (`BackendRegistry`) with capability-based operation routing
- Low-level operation IR: `OperationGraph`, `OperationType`, `DataType` enums
- Assembly backend: ARM/x86 assembly codegen and runtime (`src/backends/asmbackend/`)
- C/C++ backend: SIMD-aware codegen (NEON/SVE/AVX) and compiler invocation (`src/backends/cbackend/`)
- PTX-to-Neuron IR transpiler prototype (`src/transpiler/`)
- Genomics domain library stub (`src/domains/genomics.py`)
- `@kernel` decorator for hardware-acceleratable functions
