"""Geometry-centric visual token pruning.

This module implements GTPruner, a training-free geometry-centric token
pruning method for spatial visual features. It constructs a lightweight
geometry space from native token-level coordinates, performs local spatial
graph modeling for token importance estimation, and applies
geometry-instructed token selection (GITS) to preserve informative tokens
and spatial coverage.
"""
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class PruningResult:
    """Outputs returned by :class:`GTPruner`.

    Attributes:
        features: Selected visual features with shape ``[K, C]``.
        coordinates: Selected native token-level 3D coordinates with shape ``[K, 3]``.
        patch_indices: Token indices within each frame with shape ``[K]``.
        frame_indices: Frame indices with shape ``[K]``.
        scores: Geometry-guided importance scores for all input tokens with shape ``[T*N]``.
    """

    features: torch.Tensor
    coordinates: torch.Tensor
    patch_indices: torch.Tensor
    frame_indices: torch.Tensor
    scores: torch.Tensor


def prepare_gtpruner_coordinates(
    coordinates: torch.Tensor,
    *,
    token_shape: Optional[Tuple[int, int]] = None,
    target_shape: Optional[Tuple[int, int]] = None,
    patch_size: Optional[Tuple[int, int]] = None,
    reduction: Literal["mean", "center"] = "mean",
) -> torch.Tensor:
    """Prepare native token-level coordinates aligned with visual tokens.

    Args:
        coordinates: Token coordinates ``[T, N, 3]`` or dense coordinate maps
            ``[T, H, W, 3]``.
        token_shape: Spatial shape ``(H, W)`` of flattened input tokens. This
            is required when ``coordinates`` is flattened and ``target_shape``
            is specified.
        target_shape: Output spatial shape for adaptive pooling. Ignored when
            ``patch_size`` is provided.
        patch_size: Fixed pooling kernel ``(height, width)``. Remainder pixels
            at the bottom and right boundaries are discarded before pooling.
        reduction: ``"mean"`` for pooled coordinates or ``"center"`` for the
            coordinate nearest to each output-cell center.

    Returns:
        Row-major coordinates with shape ``[T, H_out * W_out, 3]`` and the
        same dtype as ``coordinates``.

    Notes:
        GTPruner requires continuous native 3D coordinates aligned with visual tokens.
        If position encodings require quantized coordinates, gather them separately with
        ``frame_indices`` and ``patch_indices`` from :class:`PruningResult`.
    """
    if coordinates.ndim not in (3, 4) or coordinates.shape[-1] != 3:
        raise ValueError("coordinates must be [T,N,3] or [T,H,W,3]")
    if reduction not in {"mean", "center"}:
        raise ValueError("reduction must be 'mean' or 'center'")
    if coordinates.ndim == 3:
        if target_shape is None:
            return coordinates
        if token_shape is None or coordinates.shape[1] != token_shape[0] * token_shape[1]:
            raise ValueError("token_shape must describe flattened coordinates")
        coordinates = coordinates.reshape(coordinates.shape[0], *token_shape, 3)
    t, h, w, _ = coordinates.shape
    if patch_size is not None:
        if len(patch_size) != 2 or min(patch_size) <= 0:
            raise ValueError("patch_size must be a positive (height, width) pair")
        patch_h, patch_w = patch_size
        # Fixed-window pooling uses complete patches only.
        h, w = h - h % patch_h, w - w % patch_w
        coordinates = coordinates[:, :h, :w, :]
        computed_shape = (h // patch_h, w // patch_w)
        if target_shape is not None and target_shape != computed_shape:
            raise ValueError("target_shape conflicts with patch_size and coordinate resolution")
        out_h, out_w = computed_shape
    else:
        out_h, out_w = target_shape or (h, w)
    x = coordinates.permute(0, 3, 1, 2).float()
    pool = (lambda value: F.avg_pool2d(value, kernel_size=patch_size, stride=patch_size)) if patch_size else (lambda value: F.adaptive_avg_pool2d(value, (out_h, out_w)))
    if reduction == "mean":
        pooled = pool(x)
    else:
        ys = ((torch.arange(out_h, device=x.device) + .5) * h / out_h).long().clamp_max(h - 1)
        xs = ((torch.arange(out_w, device=x.device) + .5) * w / out_w).long().clamp_max(w - 1)
        pooled = x[:, :, ys[:, None], xs[None, :]]
    return pooled.permute(0, 2, 3, 1).reshape(t, out_h * out_w, 3).to(coordinates.dtype)


class GTPruner:
    """Geometry-centric token pruning with local spatial graph modeling.

    GTPruner constructs a lightweight geometry space from native token-level
    coordinates. Local spatial graphs are built within temporal neighborhoods
    to estimate geometry-aware token importance, followed by
    geometry-instructed token selection (GITS) to preserve spatial coverage.

    Args:
        keep_ratio: Fraction of scene-level tokens to retain in ``(0, 1]``.
        sigma: Physical scale used for geometry affinity construction and spatial selection.
        windows: Temporal radius of the scoring neighborhood.
        alpha: Diffusion damping factor.
        diffusion_iter: Number of diffusion iterations.
        gits_backend: ``"streaming"`` computes suppression rows on demand.
            ``"pairwise_cache"`` precomputes identical rows in chunks and
            reuses them during greedy spatial selection at quadratic boolean-memory cost.
    """
    def __init__(self, keep_ratio=.9, sigma=.15, windows=1,
                 alpha=.85, diffusion_iter=5, gits_backend="streaming"):
        if not 0 < keep_ratio <= 1 or sigma <= 0 or windows < 0 or diffusion_iter < 0:
            raise ValueError("invalid pruning hyperparameters")
        if gits_backend not in {"streaming", "pairwise_cache"}:
            raise ValueError("gits_backend must be streaming or pairwise_cache")
        # A shared scale keeps geometry locality and spatial coverage consistent.
        self.keep_ratio, self.sigma = keep_ratio, sigma
        self.windows, self.alpha, self.diffusion_iter, self.gits_backend = windows, alpha, diffusion_iter, gits_backend

    @torch.no_grad()
    def __call__(self, features: torch.Tensor, coordinates: torch.Tensor) -> PruningResult:
        """Prune a sequence of multi-frame visual tokens.

        Args:
            features: Visual features with shape ``[T, N, C]``.
            coordinates: Native token-level 3D coordinates aligned with ``features``, with
                shape ``[T, N, 3]``.

        Returns:
            A :class:`PruningResult`. Selected entries are sorted by flattened
            frame-major index, so their frame indices are nondecreasing.
        """
        if features.ndim != 3 or coordinates.shape != (*features.shape[:2], 3):
            raise ValueError("features=[T,N,C] and coordinates=[T,N,3] are required")
        frames, tokens, channels = features.shape
        # Geometry affinity and spatial suppression operate on native 3D coordinates.
        scores = self._compute_geometry_scores(features, coordinates)
        flat_scores, flat_coords = scores.flatten(), coordinates.reshape(-1, 3)
        # Preserve frame-wise anchors for cross-view coverage.
        anchors = torch.arange(frames, device=features.device) * tokens + scores.argmax(1)
        keep = max(1, min(int(frames * tokens * self.keep_ratio), frames * tokens))
        selected = self._gits_selection(flat_scores, flat_coords, anchors, keep).sort().values
        return PruningResult(
            features.reshape(-1, channels)[selected],
            flat_coords[selected],
            selected.remainder(tokens),
            selected.div(tokens, rounding_mode="floor"),
            flat_scores,
        )

    def _compute_geometry_scores(self, features, coordinates):
        """Compute geometry-centric token importance scores using local spatial graphs."""
        eps, frames, tokens = 1e-6, *features.shape[:2]
        result = []
        for i in range(frames):
            lo, hi = max(0, i-self.windows), min(frames, i+self.windows+1)
            feat = features[lo:hi].flatten(0, 1).float()
            coord = coordinates[lo:hi].flatten(0, 1).float()
            norm = F.normalize(feat, p=2, dim=-1)
            geometry_affinity = torch.exp(
                -torch.cdist(coord, coord).square() / (2 * self.sigma**2)
            )
            visual_affinity = (norm @ norm.T).clamp_min(0)
            affinity = visual_affinity * geometry_affinity
            affinity += eps * torch.eye(affinity.shape[0], device=affinity.device, dtype=affinity.dtype)
            transition = affinity / affinity.sum(-1, keepdim=True).clamp_min(eps)
            prior = feat.norm(dim=-1).clamp_min(eps)
            prior /= prior.sum().clamp_min(eps)
            score = prior
            for _ in range(self.diffusion_iter): score = (1-self.alpha)*prior + self.alpha*(transition.T @ score)
            offset = (i-lo)*tokens
            result.append((score * score.numel())[offset:offset+tokens])
        return torch.stack(result)

    def _gits_selection(self, scores, coords, anchors, keep):
        """Perform geometry-instructed token selection.

        Frame-wise anchors are preserved first, and remaining tokens are selected
        according to importance scores with spatial suppression to maintain
        geometry coverage.
        """
        if keep <= anchors.numel():
            return anchors[scores[anchors].topk(keep).indices]
        candidates = scores.clone()
        candidates[anchors] = -torch.inf
        # This comparison excludes ``-inf`` and NaN while retaining ``+inf``.
        sorted_scores, order = candidates.sort(descending=True)
        order = order[sorted_scores > -float("inf")]
        if self.gits_backend == "pairwise_cache":
            matrix = self._build_selection_suppression_cache(coords)
            suppressed = matrix[anchors].any(0)
        else:
            matrix = None
            suppressed = torch.zeros(
                scores.numel(), dtype=torch.bool, device=scores.device
            )
            for index in anchors:
                suppressed |= torch.norm(coords - coords[index], dim=-1) < self.sigma
        extra, needed = [], keep - anchors.numel()
        for index in order:
            if len(extra) == needed:
                break
            if not suppressed[index]:
                extra.append(index)
                suppressed |= matrix[index] if matrix is not None else torch.norm(coords - coords[index], dim=-1) < self.sigma
        extra = torch.stack(extra) if extra else anchors.new_empty(0)
        if extra.numel() < needed:
            fallback = candidates.clone()
            fallback[torch.cat((anchors, extra))] = -torch.inf
            extra = torch.cat((extra, fallback.topk(needed-extra.numel()).indices))
        return torch.cat((anchors, extra))

    def _build_selection_suppression_cache(self, coords):
        """Precompute spatial suppression relations for geometry-instructed selection.

        The row for token ``i`` is computed as
        ``torch.norm(coords - coords[i], dim=-1) < sigma`` using the input
        coordinate dtype. This preserves the radius-boundary behavior of the
        streaming backend while enabling constant-time suppression-row lookup.

        Args:
            coords: Flattened native token-level 3D coordinates with shape ``[L,3]``.

        Returns:
            Boolean suppression matrix with shape ``[L, L]``. Row ``i`` marks
            tokens suppressed when token ``i`` is selected.

        Notes:
            The persistent cache has ``O(L^2)`` memory complexity. Temporary
            differences are evaluated in chunks to bound peak memory.
        """
        total = coords.shape[0]
        matrix = torch.empty(
            (total, total), dtype=torch.bool, device=coords.device
        )
        # This balances kernel parallelism with temporary-memory usage.
        chunk_size = 256
        all_coords = coords.unsqueeze(0)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            # Preserve the subtraction order used by the streaming backend.
            differences = all_coords - coords[start:end].unsqueeze(1)
            matrix[start:end] = (
                torch.norm(differences, dim=-1) < self.sigma
            )
        return matrix
