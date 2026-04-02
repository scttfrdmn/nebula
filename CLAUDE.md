# Nebula — Claude Code Guide

## Project

Scientific computing framework targeting AWS Silicon (Graviton, Trainium, Inferentia), Apple Silicon, NVIDIA (via transpiler), and FPGA. Provides a unified Python API with hardware-aware dispatch.

- **Package name**: `nebula`
- **Python**: >= 3.8
- **License**: Apache 2.0
- **Status**: Early alpha

## Build & Test

```bash
# Install in editable mode
pip install -e .

# Run all tests
pytest

# Run specific test group
pytest tests/core/
pytest tests/backends/
pytest tests/domains/
```

## Source Layout

```
src/                        # package_dir root → importable as nebula.*
├── __init__.py             # Top-level API: device(), graviton*(), use_backend(), etc.
├── core/
│   ├── __init__.py         # __version__, detector, selector
│   ├── device.py           # Device base class, DeviceContext, get_device()
│   ├── capability.py       # CapabilityDetector, BackendSelector
│   ├── kernel.py           # Kernel abstraction
│   └── lowlevel/           # Low-level operation interfaces
├── backends/
│   ├── graviton.py         # Graviton 1/2/3/3E/4 — SVE/SVE2, BF16, FP8
│   ├── trainium.py / trainium_v1.py / trainium_v2.py
│   ├── inferentia.py / inferentia_v1.py / inferentia_v2.py
│   ├── fpga.py             # F1 FPGA
│   ├── apple_silicon.py    # M1–M4 series
│   ├── asmbackend/         # ARM/x86 assembly codegen + runtime
│   └── cbackend/           # C/C++ codegen, templates, compiler invocation
├── domains/
│   └── genomics.py
└── transpiler/
    ├── ptx/                # NVIDIA PTX parser (types, module, parser)
    └── neuron/             # AWS Neuron IR codegen (targets, inferentia, module)
```

## Key Patterns

### Device context manager API
```python
import nebula

with nebula.graviton4():          # or graviton(version=4)
    ...
with nebula.device("aws.trainium", version=2):
    ...
with nebula.m3_max():
    ...
```

### Backend selection
```python
with nebula.use_assembly_backend():
    ...
with nebula.use_c_backend():
    ...
```

### Automatic selection
```python
device = nebula.create_optimal_device(workload_type="inference", precision="bf16")
```

## Hardware Version Notes

- **Graviton 3E**: `version="3E"` — 256-bit SVE, 35% higher vector perf, 200 Gbps networking (C7gn/HPC7g)
- **Graviton 4**: `version=4` — 512-bit SVE2, FP8, confidential computing
- **Inferentia 2**: `version=2` — improved model support vs Inf1
- **Apple Silicon**: versions are strings like `"M1"`, `"M2Pro"`, `"M3Max"`, `"M4"`

## Dependencies

- `numpy >= 1.20.0`
- `typing_extensions >= 4.0.0`
- Dev: `pytest`, `black`, `mypy`, `isort`
