# CLAUDE.md — Multimodal Fusion Framework

This file guides Claude when working on this codebase. Read it fully before making any changes.

---

## Project Overview

A PyTorch-based framework for fusing **sensor/time-series** and **video** modalities. The goal is a clean, extensible architecture where new modalities, encoders, and fusion strategies can be added with minimal friction.

Key design principles:
- Modality encoders are **independent and swappable**
- Fusion layers are **decoupled from encoders** — they consume embeddings, not raw data
- All components are **configurable via dataclasses**, not magic kwargs dicts
- The framework is **research-friendly first**, with a path to deployment

---

## Repository Layout

```
fusionfoundry/
├── encoders/
│   ├── base.py          # Abstract ModalityEncoder base class
│   ├── video.py         # Video encoder (CNN/ViT backbone + temporal pooling)
│   └── sensor.py        # Sensor/time-series encoder (1D Conv / Transformer)
├── fusion/
│   ├── base.py          # Abstract FusionModule base class
│   ├── concat.py        # Concatenation fusion (baseline)
│   ├── attention.py     # Cross-modal attention fusion
│   └── gated.py         # Gated/learned fusion
├── models/
│   └── fusion_model.py  # Top-level FusionModel composing encoders + fusion
├── datakit/
│   ├── dataset.py       # Base MultimodalDataset
│   ├── transforms.py    # Per-modality transform pipelines
│   └── collate.py       # Custom collate_fn for variable-length inputs
├── configs/
│   └── base_config.py   # Typed dataclass configs for all components
├── training/
│   ├── trainer.py       # Training loop (supports single-GPU and DDP)
│   └── losses.py        # Task losses + optional alignment losses
├── utils/
│   ├── logging.py       # Structured logging helper
│   └── checkpointing.py # Save/resume with full config snapshot
└── tests/
    ├── unit/
    └── integration/
```

---

## Code Style & Conventions

### Python
- **Python 3.10+** — use `match/case`, `X | Y` union types, `Self` where helpful
- **Type hints everywhere** — all function signatures, class attributes, return types
- **No bare `dict` for configs** — use `@dataclass` with typed fields and defaults
- **Docstrings** on all public classes and methods (Google style)
- Line length: **100 characters**
- Formatter: `black`; linter: `ruff`

### PyTorch
- All `nn.Module` subclasses must implement `forward()` with typed signatures
- Never use `model.cuda()` directly — use `model.to(device)` with a passed `device` argument
- Use `torch.no_grad()` for inference, not `torch.set_grad_enabled(False)`
- Prefer `F.` (functional) over instance layers for stateless ops (e.g. `F.relu`, `F.normalize`)
- Register buffers (non-parameter tensors like masks, pos encodings) with `register_buffer()`
- Shape comments on intermediate tensors are **required** for non-obvious ops:
  ```python
  x = self.proj(x)  # (B, T, D) -> (B, T, embed_dim)
  ```

### Naming
| Thing | Convention | Example |
|---|---|---|
| Modules | `PascalCase` | `SensorTransformerEncoder` |
| Config dataclasses | `PascalCase` + `Config` suffix | `VideoEncoderConfig` |
| Variables / functions | `snake_case` | `embed_sensor`, `fuse_modalities` |
| Private methods | leading `_` | `_build_positional_encoding` |
| Tensor variables | short + descriptive | `video_feat`, `sensor_emb`, `fused` |

---

## Architecture Rules

### Encoders

All encoders must subclass `ModalityEncoder` (in `encoders/base.py`):

```python
class ModalityEncoder(nn.Module):
    @property
    def output_dim(self) -> int:
        """Dimensionality of the output embedding."""
        ...

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """
        Args:
            x:    Input tensor (modality-specific shape)
            mask: Optional boolean mask (True = valid)
        Returns:
            Embedding tensor of shape (B, output_dim)
        """
        ...
```

- Encoders output a **fixed-size embedding per sample** `(B, D)` — temporal/spatial pooling happens inside the encoder, not outside
- Encoders must accept an optional `mask` argument for variable-length inputs
- Backbone weights (pretrained) should be loaded inside the encoder's `__init__`, not in training scripts

### Fusion Modules

All fusion modules must subclass `FusionModule` (in `fusion/base.py`):

```python
class FusionModule(nn.Module):
    def forward(self, embeddings: dict[str, Tensor]) -> Tensor:
        """
        Args:
            embeddings: Dict mapping modality name -> embedding (B, D_i)
        Returns:
            Fused representation (B, D_fused)
        """
        ...
```

- Fusion modules take a **dict of named embeddings** — never a positional list
- Fusion modules must be agnostic to which modalities are present; handle missing keys gracefully or raise a clear `ValueError`
- Cross-modal attention: Q from one modality, K/V from another — document this explicitly

### FusionModel (top-level)

- Composed in `models/fusion_model.py` from a config
- Responsible for routing raw inputs to the correct encoder, then passing embeddings to fusion
- Should expose a `encode_only()` method that returns the embedding dict without fusion (useful for analysis)

---

## Data Conventions

### Batch format

All datasets return a dict. The collated batch is always:

```python
{
    "video":        Tensor,        # (B, C, T, H, W) — float32, normalized
    "sensor":       Tensor,        # (B, T, D_sensor) — float32, normalized
    "sensor_mask":  Tensor,        # (B, T) — bool, True = valid timestep
    "label":        Tensor,        # task-dependent
    "meta":         list[dict],    # sample-level metadata (not batched as tensor)
}
```

- Video frames: **float32, normalized to [0, 1]** before model input (ImageNet stats if using pretrained backbone)
- Sensor data: **z-score normalized per-channel** using training set statistics
- Always pass `sensor_mask` — never assume all timesteps are valid

### Transforms

- Video and sensor transforms are **separate pipelines** defined in `data/transforms.py`
- Augmentations are **train-only** — use a `training: bool` flag, not separate transform objects
- All transforms must be **deterministic given a seed** (use `torch.Generator` not global state)

---

## Configuration

Use typed dataclasses, not raw dicts or argparse:

```python
@dataclass
class SensorEncoderConfig:
    input_dim: int
    hidden_dim: int = 256
    num_layers: int = 4
    dropout: float = 0.1
    pooling: Literal["mean", "last", "attention"] = "mean"
```

- Configs are **serializable to/from JSON** — no lambda defaults, no unserializable types
- All experiments save their full config snapshot alongside the checkpoint
- Never hardcode hyperparameters inside module `__init__` — they must come from the config

---

## Testing

- Every new module needs a **unit test** in `tests/unit/`
- Unit tests use **small synthetic tensors** (batch size 2, tiny spatial dims) — never real data
- Integration tests in `tests/integration/` test the full forward pass end-to-end
- Use `pytest`; mark slow tests with `@pytest.mark.slow`
- Shape assertions are **mandatory** in tests:
  ```python
  out = model(batch)
  assert out.shape == (B, num_classes), f"Expected ({B}, {num_classes}), got {out.shape}"
  ```
- All tests must pass on **CPU** (no GPU assumed in CI)

### Running tests
```bash
pytest tests/unit/           # fast, run before every commit
pytest tests/integration/    # slower, run before every PR
pytest -m "not slow"         # skip slow tests
```

---

## What Claude Should Do

**When implementing a new encoder:**
1. Subclass `ModalityEncoder`, implement `output_dim` and `forward()`
2. Create a corresponding `*Config` dataclass
3. Add shape comments for non-trivial tensor ops
4. Add a unit test with synthetic input
5. Register the encoder in `encoders/__init__.py`

**When implementing a new fusion strategy:**
1. Subclass `FusionModule`, implement `forward(embeddings: dict)`
2. Document which modalities are required vs optional in the docstring
3. Add a unit test that passes both a full dict and a missing-modality case

**When adding a training feature:**
1. Add config fields to the relevant dataclass — never add positional args to `Trainer.__init__`
2. Log new metrics via the structured logger, not `print()`
3. Ensure the feature degrades gracefully (e.g., feature off by default)

**When fixing a bug:**
1. Write a failing test that reproduces the bug first
2. Fix the bug
3. Confirm the test passes

---

## What Claude Should NOT Do

- Do not add dependencies without noting them in a comment on the PR — keep the dep footprint small
- Do not use `**kwargs` to pass configs through — use typed dataclasses
- Do not import inside `forward()` — all imports at module top level
- Do not use `print()` for logging — use `utils/logging.py`
- Do not modify `configs/base_config.py` without updating the JSON serialization test
- Do not fuse modalities inside an encoder — encoders produce embeddings, fusion modules combine them
- Do not use `torch.Tensor.cuda()` — always use `.to(device)`

---

## Open Design Questions (flag these in PRs)

- Temporal alignment strategy between video frames and sensor timesteps is TBD — do not hardcode an assumption; add a `# TODO: alignment` comment where it matters
- The fusion output projection layer (to task head input dim) is not yet decided — leave it configurable
- Multi-GPU / DDP strategy is in scope but not prioritised yet — keep single-GPU code clean and DDP-compatible (avoid in-place ops on parameters)
