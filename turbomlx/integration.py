"""
Integration with mlx-lm generate pipeline.

Patches scaled_dot_product_attention to apply QJL correction when
a TurboQuantKVCache is detected.
"""

import math

import mlx.core as mx
import mlx.nn as nn

from .cache import TurboQuantKVCache
from .rotating_cache import RotatingTurboQuantKVCache


_original_sdpa = None


def _turboquant_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    """Patched SDPA that applies QJL correction for TurboQuant caches."""
    if not hasattr(cache, 'turbo_bits') or not hasattr(cache, '_current_signs'):
        # Not a TurboQuant cache, use original
        return _original_sdpa(queries, keys, values, cache, scale, mask, sinks)

    compressor = cache.compressor
    if not compressor.use_qjl:
        # No QJL correction, standard path
        return _original_sdpa(queries, keys, values, cache, scale, mask, sinks)

    B, n_q_heads, L_q, D = queries.shape
    n_kv_heads = keys.shape[1]
    n_repeats = n_q_heads // n_kv_heads

    queries_scaled = queries * scale
    qjl = compressor.qjl

    # Base scores from dequantized keys
    if n_repeats > 1:
        queries_r = mx.reshape(queries_scaled, (B, n_kv_heads, n_repeats, L_q, D))
        keys_t = mx.swapaxes(keys, -2, -1)
        keys_t = mx.expand_dims(keys_t, axis=2)
        base_scores = queries_r @ keys_t
    else:
        queries_r = queries_scaled
        base_scores = queries_r @ mx.swapaxes(keys, -2, -1)

    # QJL correction
    signs = cache._current_signs
    residual_norms = cache._current_residual_norms
    sign_values = mx.where(signs, 1.0, -1.0).astype(queries.dtype)

    if n_repeats > 1:
        proj_q = queries_r @ qjl.projection.T.astype(queries.dtype)
        sign_t = mx.swapaxes(sign_values, -2, -1)
        sign_t = mx.expand_dims(sign_t, axis=2)
        correction = proj_q @ sign_t
        rn_t = mx.swapaxes(residual_norms, -2, -1).astype(queries.dtype)
        rn_t = mx.expand_dims(rn_t, axis=2)
    else:
        proj_q = queries_r @ qjl.projection.T.astype(queries.dtype)
        correction = proj_q @ mx.swapaxes(sign_values, -2, -1)
        rn_t = mx.swapaxes(residual_norms, -2, -1).astype(queries.dtype)

    correction = correction * rn_t * qjl.correction_scale
    scores = base_scores + correction

    # Apply mask
    if mask is not None:
        if isinstance(mask, str) and mask == "causal":
            L_kv = keys.shape[2]
            q_off = L_kv - L_q
            q_indices = mx.arange(q_off, q_off + L_q)
            k_indices = mx.arange(L_kv)
            mask = q_indices[:, None] >= k_indices[None]
        if hasattr(mask, 'dtype'):
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
            else:
                scores += mask

    weights = mx.softmax(scores, axis=-1, precise=True)

    # Value computation
    if n_repeats > 1:
        values_e = mx.expand_dims(values, axis=2)
        out = weights @ values_e
        out = mx.reshape(out, (B, n_q_heads, L_q, D))
    else:
        out = weights @ values

    return out


_patched_modules = []


def patch_sdpa(model=None):
    """Monkey-patch scaled_dot_product_attention for TurboQuant.

    If model is provided, patches only the specific model's module.
    Otherwise patches base and all already-imported model modules.
    """
    global _original_sdpa
    import sys
    import mlx_lm.models.base as base_module

    if _original_sdpa is None:
        _original_sdpa = base_module.scaled_dot_product_attention

    base_module.scaled_dot_product_attention = _turboquant_sdpa

    # Patch already-imported model modules
    for name, mod in list(sys.modules.items()):
        if name.startswith("mlx_lm.models.") and mod is not None:
            if hasattr(mod, 'scaled_dot_product_attention'):
                if mod.scaled_dot_product_attention is not _turboquant_sdpa:
                    _patched_modules.append((mod, mod.scaled_dot_product_attention))
                    mod.scaled_dot_product_attention = _turboquant_sdpa


def unpatch_sdpa():
    """Restore original scaled_dot_product_attention in all patched modules."""
    global _original_sdpa
    if _original_sdpa is not None:
        import mlx_lm.models.base as base_module
        base_module.scaled_dot_product_attention = _original_sdpa
        for mod, orig_fn in _patched_modules:
            mod.scaled_dot_product_attention = orig_fn
        _patched_modules.clear()
        _original_sdpa = None


def _infer_layer_plan(args, num_layers):
    """Decide per-layer cache kind from model args.

    Returns a list of dicts, one per layer, each with:
        kind: "global" or "sliding"
        sliding_window: int (only meaningful for sliding)
        head_dim: int or None — layer-specific head_dim (Gemma 4 uses
            `head_dim=256` for sliding and `global_head_dim=512` for
            global; single `head_dim` otherwise).

    Supports three config styles used by mlx-lm Gemma-family models:
      * Gemma 3: `sliding_window_pattern` + `sliding_window` (algorithmic).
      * Gemma 3n / Gemma 4: `layer_types` (explicit list of
          "full_attention" / "sliding_attention").
      * Everything else (Llama, Qwen, etc.): all global layers.

    Note on Gemma 4 26B/31B `attention_k_eq_v=True`: this flag means the
    model's Wk and Wv projection *weights* are tied, NOT that the K/V
    tensors arriving at the cache are identical. In mlx-lm's
    implementation, RoPE is applied to K but not V, so the tensors that
    reach `update_and_fetch()` are distinct (cos ≈ 0.85–0.95 on Gemma 4
    31B global layers, not 1.0). We therefore always compress K and V
    separately — K/V sharing at the cache level would silently corrupt
    generation on these models.
    """
    layer_types = getattr(args, "layer_types", None)
    pattern = getattr(args, "sliding_window_pattern", None)
    sliding_window = getattr(args, "sliding_window", None)
    # Gemma 4 per-layer-type head_dim. `head_dim` is the sliding dim;
    # `global_head_dim` (when set) overrides for global layers.
    global_head_dim = getattr(args, "global_head_dim", None)

    plan = []
    for i in range(num_layers):
        if layer_types is not None and i < len(layer_types):
            is_sliding = layer_types[i] == "sliding_attention"
        elif pattern is not None and sliding_window is not None:
            # Matches gemma3_text.py: last layer of each block is global.
            is_sliding = (i % pattern) != (pattern - 1)
        else:
            is_sliding = False

        if is_sliding:
            plan.append({
                "kind": "sliding",
                "sliding_window": sliding_window,
                "head_dim": None,  # use default
            })
        else:
            plan.append({
                "kind": "global",
                "sliding_window": None,
                "head_dim": global_head_dim,  # Gemma 4: 512 for global
            })
    return plan


def make_turboquant_cache(
    model: nn.Module,
    bits: float = 3,
    head_dim: int | None = None,
    *,
    keep: int = 0,
    patch: bool = True,
) -> list:
    """Create per-layer TurboQuant caches matching the model's attention pattern.

    Hybrid caches: for Gemma-family models with sliding/full interleaving,
    returns `RotatingTurboQuantKVCache` for sliding layers and
    `TurboQuantKVCache` for global layers. For standard (Llama/Qwen/etc.)
    models, returns all `TurboQuantKVCache`.

    Args:
        model: mlx-lm model
        bits: TurboQuant bits per coordinate (2-4, fractional allowed)
        head_dim: Head dimension (auto-detected if None)
        keep: Attention-sink tokens preserved across rotation (sliding only).
        patch: If True, also monkey-patch SDPA for QJL-ready paths.

    Returns:
        List of cache objects, one per layer — length matches
        `len(model.layers)` (or `first_kv_shared_layer_idx` for Gemma 3n).
    """
    # Multimodal wrappers (e.g. Gemma 3 4B/12B/27B, Gemma 3n, eventually
    # Gemma 4) expose a `language_model` submodule with the real text args.
    # The outer `model.args` only has the vision-language config and is
    # missing `head_dim` / `sliding_window` / `layer_types`.
    if hasattr(model, "language_model") and hasattr(model.language_model, "args"):
        args = model.language_model.args
    else:
        args = model.args

    if head_dim is None:
        head_dim = getattr(args, "head_dim", None)
        if head_dim is None and hasattr(args, "hidden_size") and hasattr(args, "num_attention_heads"):
            head_dim = args.hidden_size // args.num_attention_heads
        if head_dim is None:
            raise ValueError("Could not auto-detect head_dim.")

    # Cross-layer KV sharing (Gemma 3n: `first_kv_shared_layer_idx`;
    # Gemma 4: `num_kv_shared_layers` — the last N layers share KV).
    # Only build caches up to the first shared layer; the model reuses
    # earlier caches for later layers via its own routing.
    num_layers = len(model.layers)
    first_shared = getattr(args, "first_kv_shared_layer_idx", None)
    if first_shared is None:
        n_shared = getattr(args, "num_kv_shared_layers", None)
        if n_shared:
            first_shared = num_layers - int(n_shared)
    if first_shared is not None:
        num_layers = first_shared

    plan = _infer_layer_plan(args, num_layers)

    if patch:
        patch_sdpa()

    caches = []
    for entry in plan:
        layer_head_dim = entry["head_dim"] or head_dim
        if entry["kind"] == "sliding":
            caches.append(RotatingTurboQuantKVCache(
                bits=bits,
                head_dim=layer_head_dim,
                max_size=entry["sliding_window"],
                keep=keep,
            ))
        else:
            caches.append(TurboQuantKVCache(
                bits=bits,
                head_dim=layer_head_dim,
            ))
    return caches
