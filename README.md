# Geometry is the Top Priority: Accelerating 3D Multimodal Large Language Models via Geometry-centric Token Pruning

[![Conference](https://img.shields.io/badge/AAAI-2027-blue)](https://aaai.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)

## Overview

Official PyTorch implementation of **GTPruner**, a training-free, geometry-centric token pruning method for accelerating 3D multimodal large language models.

GTPruner uses native token-level 3D coordinates to preserve spatial coverage while removing redundant visual tokens. It combines **local spatial graph modeling** for geometry-guided importance estimation with **Geometry-Instructed Token Selection (GITS)** for spatially distributed token selection. No additional geometry estimation model or model fine-tuning is required.

<p align="center">
  <img src="assets/framework.png" width="100%" alt="Overview of GTPruner: local spatial graph modeling and geometry-instructed token selection.">
</p>

## Results

Paper-reported average performance retention across ScanRefer, Multi3DRefer, Scan2Cap, ScanQA, and SQA3D:

| Backbone | Visual tokens pruned | Average performance retained |
| :--- | :---: | :---: |
| Video-3D-LLM | 60% | 98.5% |
| Video-3D-LLM | 80% | 97.2% |
| Video-3D-LLM | **90%** | **95.5%** |
| 3DRS | **90%** | **92.4%** |

On Video-3D-LLM at 90% pruning, the paper reports **2.68× end-to-end speedup** and **0.032 s pruning overhead**, measured on a single NVIDIA A800. These are the paper's experimental results; latency depends on hardware, model configuration, and implementation settings.

## Installation

```bash
git clone --recurse-submodules https://github.com/yuhan0802/GTPruner.git
cd GTPruner
```

If you have already cloned the repository:

```bash
git submodule update --init --recursive
```

The standalone pruning module requires **PyTorch**. Install a PyTorch build appropriate for your CUDA environment following the [official instructions](https://pytorch.org/get-started/locally/). To run a backbone, follow its own environment setup rather than installing both upstream projects into the same environment.

## Quick Start

Run this example from the repository root:

```python
import torch
from gtpruner import GTPruner

# T frames, N tokens per frame, C feature channels.
T, N, C = 4, 16, 32
device = "cuda" if torch.cuda.is_available() else "cpu"
features = torch.randn(T, N, C, device=device)
coordinates = torch.rand(T, N, 3, device=device)

pruner = GTPruner(
    keep_ratio=0.10,  # Retain 10% of tokens, i.e., prune 90%.
    sigma=0.15,
    windows=1,
    alpha=0.85,
    diffusion_iter=5,
    gits_backend="streaming",
)
result = pruner(features, coordinates)
print(result.features.shape)       # [6, 32]
print(result.coordinates.shape)    # [6, 3]
print(result.frame_indices.shape)  # [6]
```

The retained token budget is `K = max(1, int(T * N * keep_ratio))`. When `K >= T`, at least one token is retained from every frame; otherwise, anchors from the `K` highest-scoring frames are retained.
`coordinates[t, n]` must be the native continuous 3D coordinate of `features[t, n]`, in a shared scene coordinate system. The coordinate unit must match `sigma` (e.g., meters). Random inputs above demonstrate the API only.

## Using GTPruner with Video-3D-LLM and 3DRS

The upstream projects are included as Git submodules, each pinned to a specific commit:

| Backbone | Local directory | Upstream setup and evaluation |
| :--- | :--- | :--- |
| Video-3D-LLM | `Video-3D-LLM` | [Official instructions](https://github.com/LaVi-Lab/Video-3D-LLM#readme) |
| 3DRS | `3DRS` | [Official instructions](https://github.com/Visual-AI/3DRS#readme) |

### 1. Prepare a backbone

Follow the selected upstream README to install its environment and obtain its checkpoints, datasets, and preprocessing outputs. GTPruner itself introduces no additional learned checkpoint.

Make the root module importable when running from an upstream directory. From the GTPruner root:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd Video-3D-LLM  # Or 3DRS.
```

### 2. Prune aligned visual features and coordinates

For both backbones, start from `llava/model/llava_arch.py`: inspect `encode_images` / `encode_multimodals` for visual feature preparation and `prepare_inputs_labels_for_multimodal` for coordinate handling and language-model sequence assembly. Insert pruning after the backbone has completed operations requiring the original dense token grid.

In the backbone's visual-input preparation path, call GTPruner once visual features and matching native 3D coordinates are available, before the visual sequence is inserted into the language model. Use the same token grid and frame order for both inputs.

```python
from gtpruner import GTPruner, prepare_gtpruner_coordinates

# visual_features: [T, N, C]
# dense_world_coordinates: [T, H, W, 3], aligned with the processed images.
coordinates = prepare_gtpruner_coordinates(
    dense_world_coordinates,
    target_shape=(token_grid_height, token_grid_width),
)

result = GTPruner(keep_ratio=0.10, sigma=0.15, windows=1)(
    visual_features, coordinates
)
selected_visual_features = result.features  # [K, C]
selected_coordinates = result.coordinates  # [K, 3]
```

If token-level coordinates already have shape `[T, N, 3]`, pass them directly. Apply the backbone's image resizing, cropping, and token-grid transformations consistently to the coordinate maps. Use continuous native coordinates for pruning; gather any quantized coordinates used for positional encoding separately.

For a known fixed patch size, coordinate pooling can instead use:

```python
coordinates = prepare_gtpruner_coordinates(
    dense_world_coordinates,
    patch_size=(patch_height, patch_width),
    reduction="mean",
)
```

Use the backbone's actual patch size. Fixed-size pooling discards incomplete boundary patches; `target_shape` uses adaptive pooling. The output coordinate grid must exactly match the visual feature grid.

### 3. Keep the remaining visual metadata aligned

Use the returned indices to select every corresponding token-level positional encoding or metadata tensor:

```python
T, N, C = visual_features.shape
selected_indices = result.frame_indices * N + result.patch_indices

# token_metadata has leading dimensions [T, N, ...].
selected_metadata = token_metadata.flatten(0, 1).index_select(
    0, selected_indices
)
```

The output is a flattened, frame-major sequence with variable token counts per frame. Keep it as `[K, C]`; use `result.frame_indices` if the backbone needs frame grouping. Update attention masks, position IDs, visual placeholder expansion, and sequence lengths wherever the backbone derives them from the original token count. Preserve special tokens separately from the patch-token pruning inputs.

The submodules retain their upstream implementations. The snippets describe the integration points; add the pruning call to the selected backbone and then use its official inference and evaluation commands. If batching multiple scenes, prune each scene separately and rebuild the batch padding and masks afterward.

## Parameters

| Parameter | Description | Paper setting |
| :--- | :--- | :--- |
| `keep_ratio` | Fraction of visual tokens retained | `0.10` for 90% pruning |
| `sigma` | Gaussian bandwidth and spatial suppression radius | `0.15` |
| `windows` | Temporal neighborhood radius | `1` |
| `alpha` | Importance propagation damping factor | `0.85` |
| `diffusion_iter` | Number of propagation iterations | `5` |
| `gits_backend` | `streaming` or `pairwise_cache` | Implementation option |

The constructor defaults to `keep_ratio=0.9`; set it explicitly for the desired pruning ratio. `streaming` computes suppression relations on demand. `pairwise_cache` caches them with quadratic boolean-memory cost.

## Citation

```bibtex
@inproceedings{liu2027gtpruner,
  title={Geometry is the Top Priority: Accelerating 3D Multimodal Large Language Models via Geometry-centric Token Pruning},
  author={Liu, Yuhan and Chen, Jingcheng and Deng, Yongjian and Liu, Yuqi and Peng, Jun and Zhou, Yiyi and Cao, Liujuan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## Acknowledgements

We thank the authors of [Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM) and [3DRS](https://github.com/Visual-AI/3DRS) for their open-source implementations. Please also cite the corresponding backbone papers when using their code or models. Each submodule retains its upstream license; dataset and checkpoint terms are provided by their respective sources.

## License

GTPruner is released under the [Apache License 2.0](LICENSE). The bundled Git submodules retain their respective upstream licenses.
