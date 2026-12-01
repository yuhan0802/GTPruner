# GTPruner: Usage Guide

`gt_pruner.py` implements **GTPruner**, a training-free and geometry-centric token pruning method for efficient 3D-MLLMs.

Given visual token features and their aligned **native token-level 3D coordinates**, GTPruner constructs a lightweight geometry space with local spatial graph modeling, estimates token importance through geometry-guided information propagation, and performs **geometry-instructed token selection (GITS)** to preserve informative tokens and spatial coverage.

## Installation

Copy `gt_pruner.py` into your project and import the public API:

```python
from gt_pruner import GTPruner, prepare_gtpruner_coordinates
```

The only runtime dependency is PyTorch.

## Minimal Example

```python
import torch
from gt_pruner import GTPruner

# T frames, N visual tokens per frame, and C feature channels.
features = torch.randn(T, N, C, device="cuda")

# Native token-level 3D coordinates aligned with visual tokens.
coordinates = torch.randn(T, N, 3, device="cuda")

pruner = GTPruner(
    keep_ratio=0.10,
    sigma=0.15,
    windows=1,
    gits_backend="pairwise_cache",
)

result = pruner(features, coordinates)

selected_features = result.features
selected_coordinates = result.coordinates
frame_ids = result.frame_indices
patch_ids = result.patch_indices
```

The number of retained tokens is:

```text
K = max(1, int(T * N * keep_ratio))
```

When the token budget permits, GTPruner preserves at least one token from each frame to maintain cross-view coverage. The returned tokens are sorted in frame-major order, and `frame_indices` is nondecreasing.

## Coordinate Alignment

The `coordinates` input must exactly correspond to the visual tokens:

```text
features[t, n] ↔ coordinates[t, n]
```

Coordinates should preserve the native 3D spatial correspondence of visual tokens. Metric coordinates (e.g., world coordinates in meters) are preferred when available.

For dense coordinate maps, use `prepare_gtpruner_coordinates` to aggregate coordinates into the visual-token resolution:

```python
# dense_world_coordinates: [T, H, W, 3]

coordinates = prepare_gtpruner_coordinates(
    dense_world_coordinates,
    patch_size=(14, 14),
    reduction="mean",
)
```

For arbitrary backbones or resamplers with known output grids, specify the target token resolution:

```python
coordinates = prepare_gtpruner_coordinates(
    dense_world_coordinates,
    target_shape=(token_grid_height, token_grid_width),
)
```

If a model uses a separate coordinate representation (e.g., discretized position embeddings), select the corresponding entries using the returned indices:

```python
flat_pe_coordinates = pe_coordinates.reshape(
    -1, pe_coordinates.shape[-1]
)

selected = (
    result.frame_indices * tokens_per_frame
    + result.patch_indices
)

selected_pe_coordinates = flat_pe_coordinates.index_select(
    0, selected
)
```

## Key Parameters

- `keep_ratio`
  Fraction of visual tokens retained by GTPruner.

- `sigma`
  Physical scale used for geometry affinity construction and geometry-instructed token selection. The coordinate unit should match the physical unit of `sigma`.

- `windows`
  Temporal radius used in local spatial graph modeling.
  `windows=1` considers the current frame and adjacent frames when available.

- `gits_backend`
  Backend for geometry-instructed token selection:

  - `"streaming"`: computes spatial suppression relations on demand with lower memory usage.
  - `"pairwise_cache"`: precomputes pairwise spatial relations for faster selection with additional memory cost.

Both backends follow the same spatial suppression criterion and produce identical selections under the same input.

## Integration Note

GTPruner outputs a flattened variable-length token sequence.

The selected tokens should **not** be reshaped back to `[T, N, C]`, since different frames may retain different numbers of tokens.

For downstream models requiring frame grouping, use:

```python
result.frame_indices
```

to recover the frame-wise token assignment.
