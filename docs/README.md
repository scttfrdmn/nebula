# Nebula Documentation

User-facing documentation for the Nebula framework. Architecture, strategy, and development
workflow live in the top-level [CLAUDE.md](../CLAUDE.md).

## Hardware Guides

- [AWS Graviton Guide](aws-graviton-guide.md) — Graviton 1–4, SVE/SVE2, HPC and networking optimization
- [Apple Silicon Guide](apple-silicon-guide.md) — M1–M4 (Pro/Max/Ultra), Neural Engine, AMX

## Backend Guides

- [Low-Level Backend Architecture](low-level-backend-architecture.md) — `src/core/lowlevel/` design reference
- [Pluggable Backend Architecture](nebula-pluggable-backend.md) — how backends register and dispatch
- [Assembly Backend Guide](assembly-backend-guide.md) — ARM/x86 assembly codegen and runtime
- [C/C++ Backend Guide](c-backend-guide.md) — SIMD-aware C codegen (NEON/SVE/AVX)
- [Compiler Support](compiler-support.md) — compiler detection and invocation
- [BLAS Implementation](nebula-blas-implementation.md) — BLAS-level tile backend operations

## Language and API

- [Language Design](nebula-language-design.md) — multi-language frontend vision (see CLAUDE.md §3 for current Go core direction)
- [Practical Usage](nebula-practical-usage.md) — coding patterns and examples

## Tile Programming (v0.2.0+)

- [PXIR v2 Spec](pxir-v2-spec.md) — tile IR operation set *(created in v0.2.0)*
- [Tile Programming Guide](tile-programming-guide.md) — `@nb.tile_kernel` user guide *(created in v0.2.0)*
