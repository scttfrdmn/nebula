# Nebula — Claude Code Guide

## 1. Project Identity

Nebula is a scientific computing framework targeting heterogeneous hardware with a unified Python
API. It provides hardware-aware dispatch, capability detection, and backend selection across:

| Platform | Versions |
|----------|----------|
| AWS Graviton | 1, 2, 3, 3E, 4 |
| AWS Trainium | v1 (trn1), v2 (trn2) |
| AWS Inferentia | v1 (inf1), v2 (inf2) |
| AWS FPGA | F1 instances |
| Apple Silicon | M1–M4 (Pro/Max/Ultra variants) |
| NVIDIA | Via tile IR backend (v0.3.0+) |

- **Package**: `nebula`
- **Python**: >= 3.8
- **License**: Apache 2.0 — Copyright 2026 Scott Friedman
- **Version**: 0.1.0 (early alpha)
- **Status**: Pre-production. API subject to change.

---

## 2. Architecture That Survives v2

These design decisions are correct and must not be undone during the v1→v2 pivot:

**Device context managers** — the crown jewel. Neither cuTile nor NKI provides cross-vendor
hardware dispatch. This is Nebula's genuine differentiator.

```python
with nebula.graviton4():                         # or graviton(version=4)
    ...
with nebula.device("aws.trainium", version=2):
    ...
with nebula.m3_max():
    ...
```

**Capability detection and optimal device selection** — auto-selection in heterogeneous
environments where a researcher has access to both GPU and Trainium:

```python
device = nebula.create_optimal_device(workload_type="inference", precision="bf16")
```

**Pluggable backend architecture** — `src/core/lowlevel/backend.py` defines `LowLevelBackend`
and `BackendRegistry`. Every new backend (including tile backends) registers here. The interface
is the stable surface, not the implementations.

**Domain library pattern** — `src/domains/` provides hardware-accelerated domain-specific
libraries. Genomics is the current exemplar. The pattern survives into v2.

---

## 3. Strategic Direction — The Tile-Native Pivot

### Why Tiles

Three things converged by April 2026:

1. **NVIDIA shipped CUDA Tile (December 2025).** CUDA 13.1 introduced tile-based programming
where developers describe operations on rectangular data chunks and the compiler handles thread
mapping. cuTile Python, cuTile.jl, and cuTile BASIC all emit CUDA Tile IR bytecode, proving the
model is language-agnostic.

2. **AWS already had tile programming for systolic hardware.** NKI (Neuron Kernel Interface)
provides tile-level programming for Trainium's systolic arrays. NKI predates cuTile and targets
fundamentally different hardware, but the programming model — load tiles, operate on tiles, store
tiles — is identical.

3. **The tile model is now the de facto standard.** Triton (block-level, PyTorch-coupled),
Pallas/JAX (XLA tile ops) — the industry has converged on tiles as the right abstraction
granularity for accelerated compute.

### The Core Thesis

**The tile is the universal compute primitive.** On NVIDIA GPUs, the tile abstraction *hides*
thread-level complexity (compiler decomposes to SIMT threads). On Trainium, the tile abstraction
*matches* the hardware's natural granularity (128×128 systolic array fed directly by 128×128
tiles).

What Nebula uniquely provides: *a vendor-neutral tile programming model with pluggable backends
targeting both GPU tile architectures and systolic arrays through a unified IR.* Nobody else does
this:

- NVIDIA owns cuTile — locked to their hardware
- AWS owns NKI — locked to Trainium
- OpenAI's Triton — block-level, PyTorch-coupled, no systolic path
- Google's Pallas/JAX — XLA-coupled, cannot rewrite algorithms at the tile level

### PXIR v2: Tile-Native MLIR Dialect

PXIR becomes the tile-level IR that Nebula owns. It is an MLIR dialect — non-negotiable, since
both NVIDIA's Tile IR and NKI's compiler are MLIR-based. Sharing the framework enables direct
lowering paths without hand-rolling two separate transpilers.

**Operation set:**
- Memory: `tile.load`, `tile.store`, `tile.alloc`
- Compute: `tile.matmul`, `tile.add`, `tile.mul`, `tile.reduce`, `tile.softmax`, `tile.transpose`
- Control: `tile.grid`, `tile.block_id`, `tile.launch`
- Sync: `tile.barrier`, `tile.async_copy` (exposed only when backend requires explicit sync)

**Backend lowering architecture:**

```
                 Nebula Tile DSL (Python / Go / future frontends)
                                     │
                                     ▼
                         ┌───────────────────────┐
                         │  PXIR (tile-native     │
                         │  MLIR dialect)         │
                         └───────────┬───────────┘
                                     │
                     ┌───────────────┼───────────────┐
                     │               │               │
                     ▼               ▼               ▼
             ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
             │ NVIDIA       │ │ Trainium     │ │ Future       │
             │ PXIR →       │ │ PXIR →       │ │ PXIR →       │
             │ CUDA Tile IR │ │ NKI IR       │ │ ROCm/Metal/  │
             │ → tileiras   │ │ → neuronxcc  │ │ WebGPU       │
             │ → PTX        │ │ → NEFF       │ │              │
             └──────────────┘ └──────────────┘ └──────────────┘
```

### Why Trainium Is Essential

Trainium's NeuronCores are built around 128×128 systolic arrays (Tensor Engine). The tile model
*matches* the hardware — a 128×128 tile feeds directly into the systolic array. Programmer
mental model:

```
HBM → (DMA load) → SBUF → (tile ops across engines) → SBUF → (DMA store) → HBM
```

Four async engines per NeuronCore: Tensor (matmul), Vector (reductions), Scalar (element-wise),
GpSimd. PXIR backend maps `tile.matmul` → TensorE, `tile.reduce` → VectorE, element-wise →
ScalarE, and inserts synchronization barriers. NKI's compiler is open-source and MLIR-based,
sharing the framework with NVIDIA's toolchain.

The tile model is stable across Trainium generations (v2, v3/NeuronCore-v4 MXFP8/MXFP4) — the
abstraction holds, tile sizes change.

### What Gets Deprecated in v2

- **Thread-level kernel.py** (`src/core/kernel.py`) → replaced by `@nb.tile_kernel`
- **PTX-to-Neuron transpiler** (`src/transpiler/`) → replaced by PXIR backend lowering; moved
  to `src/transpiler/legacy/` for one release cycle before deletion
- **Assembly and C backends as primary paths** → subsumed by tile backends; retained only for
  CPU tile execution via SIMD on Graviton/Apple Silicon

### The Go Core (v1.0.0)

Runtime dispatch, backend selection, IR manipulation, and compilation orchestration will be
implemented in Go at v1.0.0:
- Go is the primary language across Playground Logic projects (scout, Canopy, Strata, ObjectFS)
- Single-binary deployment fits the Canopy model
- CGo provides clean FFI to CUDA runtime, Neuron SDK, and MLIR C API
- Performance-critical paths execute on the accelerator, not the host — host dispatch overhead
  is irrelevant

Python DSL surface stays (via CGo/ctypes to the Go core). Go becomes a first-class frontend.

---

## 4. v2 Roadmap

| Milestone | Version | Description |
|-----------|---------|-------------|
| Foundation | v0.1.0 | License year, CHANGELOG, CI, test coverage, docs cleanup. No new features. |
| Tile Prototype | v0.2.0 | `@nb.tile_kernel`, PXIR v2 spec, NumPy CPU reference backend, 5 canonical kernels. |
| NVIDIA Backend | v0.3.0 | PXIR → CUDA Tile IR → tileiras → PTX. Benchmark vs native cuTile. |
| Trainium Backend | v0.4.0 | PXIR → NKI IR → neuronxcc. Engine dispatch, SBUF/PSUM. Benchmark vs native NKI. |
| Production | v1.0.0 | Go core, Python bindings via CGo, stable API, PyPI publication, Canopy integration. |
| Post-1.0 | — | AMD ROCm, Apple Metal (AMX), WebGPU compute shaders. |

The v0.2.0 tile prototype is the most important milestone: it proves the programming model,
validates the tile abstraction, and produces CI-runnable tests that gate all subsequent hardware
backend work.

---

## 5. Source Layout

### Current (v0.1.x)

```
src/                        # package_dir root → importable as nebula.*
├── __init__.py             # Top-level API: device(), graviton*(), use_backend(), etc.
├── core/
│   ├── __init__.py         # __version__, detector, selector
│   ├── device.py           # Device base class, DeviceContext, get_device()
│   ├── capability.py       # CapabilityDetector, BackendSelector
│   ├── kernel.py           # Thread-level kernel abstraction (deprecated in v2)
│   └── lowlevel/           # Low-level operation interfaces
│       ├── backend.py      # LowLevelBackend interface, BackendType/Architecture enums
│       ├── operation.py    # Operation, OperationType, DataType, OperationGraph
│       └── integration.py  # Registry, execute_operation, vector_add, matrix_multiply
├── backends/
│   ├── graviton.py         # Graviton 1/2/3/3E/4 — SVE/SVE2, BF16, FP8
│   ├── trainium*.py        # Trainium v1/v2 generic + version-specific
│   ├── inferentia*.py      # Inferentia v1/v2 generic + version-specific
│   ├── fpga.py             # F1 FPGA backend
│   ├── apple_silicon.py    # M1–M4 series (Pro/Max/Ultra variants)
│   ├── asmbackend/         # ARM/x86 assembly codegen + runtime
│   └── cbackend/           # C/C++ codegen, templates, compiler invocation
├── domains/
│   └── genomics.py
└── transpiler/
    ├── ptx/                # NVIDIA PTX parser (deprecated in v2)
    └── neuron/             # AWS Neuron IR codegen (deprecated in v2)
```

### Planned additions

```
src/
├── core/
│   └── tile/               # Tile DSL: @nb.tile_kernel, primitives (v0.2.0)
├── ir/
│   └── pxir/               # PXIR tile-native MLIR dialect (v0.2.0)
├── backends/
│   ├── numpy_tile/         # NumPy reference backend for tile execution (v0.2.0)
│   ├── nvidia/             # PXIR → CUDA Tile IR → tileiras (v0.3.0)
│   └── trainium_tile/      # PXIR → NKI IR → neuronxcc (v0.4.0)
└── kernels/                # Canonical tile kernels (v0.2.0)
```

---

## 6. Development Workflow

**Branch naming**: `feat/<issue-number>-short-desc` for features, `fix/<issue-number>-short-desc`
for bugs. Example: `feat/15-tile-kernel-decorator`.

**Commit style** (conventional commits):
- `feat:` new capability
- `fix:` bug fix
- `refactor:` restructuring, no behavior change
- `docs:` documentation only
- `test:` test additions or fixes
- `chore:` CI, deps, configuration

**PR requirements:**
- All CI checks green (black, isort, mypy, pytest)
- `CHANGELOG.md` `[Unreleased]` section updated
- Every PR linked to a GitHub issue
- Every issue and PR assigned to a milestone

**Issue-first**: All non-trivial work starts with a GitHub issue. Issues are the source of
truth. Use GitHub Projects board to track status (Backlog → Ready → In Progress → In Review →
Done).

---

## 7. Build, Test, Lint

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=term-missing

# Run specific test group
pytest tests/core/
pytest tests/backends/
pytest tests/domains/

# Format and lint
black src/ tests/
isort src/ tests/
mypy src/
```

**Coverage targets by milestone:**
- v0.1.0: >70% line coverage on `src/core/`
- v0.2.0: >80% on `src/core/` and `src/backends/numpy_tile/`
- v0.3.0+: >80% overall; hardware tests gated by available hardware in CI

---

## 8. Hardware Version Notes

- **Graviton 3E**: `version="3E"` — 256-bit SVE, 35% higher vector perf vs G3, 200 Gbps
  networking (C7gn/HPC7g)
- **Graviton 4**: `version=4` — 512-bit SVE2, FP8, confidential computing
- **Trainium v2**: Larger systolic arrays, faster vector engine, improved DMA vs v1
- **Inferentia 2**: `version=2` — 2 NeuronCores, BF16 preferred, FP8/INT4 support vs Inf1
- **Apple Silicon**: versions are strings like `"M1"`, `"M2Pro"`, `"M3Max"`, `"M4"`

---

## 9. Dependencies

**Runtime:**
- `numpy >= 1.20.0`
- `typing_extensions >= 4.0.0`

**Dev:**
- `pytest >= 7.0.0`, `pytest-cov >= 4.0.0`
- `black >= 23.0.0`, `isort >= 5.0.0`, `mypy >= 1.0.0`

**Future build dependencies (v0.3.0+):**
- Go 1.22+ (host runtime, v1.0.0)
- LLVM/MLIR (PXIR dialect compilation, v0.2.0+)
- CUDA Toolkit 13.1+ and tileiras (NVIDIA backend, v0.3.0)
- AWS Neuron SDK (Trainium/Inferentia backends, v0.4.0)

---

## 10. Docs Directory Guide

User-facing documentation lives in `docs/`. Strategy and architecture live in this file.
Planning docs have been removed — their content is consolidated above.

| File | What it covers |
|------|----------------|
| `aws-graviton-guide.md` | Graviton 1–4 details, SVE/SVE2, HPC/networking optimization |
| `apple-silicon-guide.md` | M1–M4 details, Neural Engine, AMX |
| `assembly-backend-guide.md` | ARM/x86 assembly codegen and runtime (v1 backend) |
| `c-backend-guide.md` | C/C++ codegen with NEON/SVE/AVX SIMD (v1 backend) |
| `nebula-language-design.md` | Multi-language frontend vision; Go core is the current primary non-Python path (see §3) |
| `nebula-pluggable-backend.md` | Pluggable backend architecture — the design tile backends extend |
| `nebula-practical-usage.md` | Practical coding patterns and examples |
| `nebula-blas-implementation.md` | BLAS-level operations; relevant for tile backend implementations |
| `low-level-backend-architecture.md` | `src/core/lowlevel/` design reference |
| `compiler-support.md` | C backend compiler support; will expand to cover MLIR/tileiras |
| `pxir-v2-spec.md` | *(v0.2.0)* Tile IR operation set specification |
| `tile-programming-guide.md` | *(v0.2.0)* User guide for `@nb.tile_kernel` programming |
