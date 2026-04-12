"""
RotatingTurboQuantKVCache: sliding-window variant of TurboQuantKVCache.

Mirrors mlx-lm's RotatingKVCache (circular buffer of length max_size) but
stores compressed indices + norms rather than raw float KV. Compression
and dequantization reuse TurboQuantCompressor unchanged — only the
buffer-management layer changes.

Used for Gemma 3/3n/4 sliding-attention layers, where the cache must
evict oldest tokens once it exceeds the sliding window.
"""

import mlx.core as mx

from .turbo_quant import TurboQuantCompressor
from .packing import pack_indices, unpack_indices


class RotatingTurboQuantKVCache:
    """TurboQuant-compressed rotating KV cache for sliding-window attention.

    Args:
        bits: Bits per coordinate (2-4, supports 0.5 increments).
        head_dim: Dimension of each attention head.
        max_size: Sliding window size (e.g., 512 or 1024 for Gemma).
        keep: Number of initial tokens to preserve across rotation (e.g.,
            attention-sink tokens). Default 0 matches Gemma 3 / Gemma 3n.
        key_seed: RNG seed for key rotation matrix.
        value_seed: RNG seed for value rotation matrix.
    """

    step = 256

    def __init__(
        self,
        bits: float = 3,
        head_dim: int = 128,
        max_size: int = 512,
        keep: int = 0,
        key_seed: int = 42,
        value_seed: int = 43,
    ):
        self.turbo_bits = bits
        self.head_dim = head_dim
        self.max_size = max_size
        self.keep = keep
        self.offset = 0
        self._idx = 0

        self.compressor = TurboQuantCompressor(
            bits=bits, dim=head_dim,
            key_seed=key_seed, value_seed=value_seed,
        )

        self._fractional = self.compressor.fractional
        if self._fractional:
            self._pack_indices = False
        else:
            self._pack_indices = True
            self._key_bits = self.compressor.key_pq.bits
            self._val_bits = self.compressor.value_pq.bits

        # Circular buffers: indices (packed uint32 or uint8), norms (fp).
        # Same (B, n_kv_heads, T, dim) layout as RotatingKVCache — all the
        # mlx-lm helpers (`_trim`, `_temporal_order`, slice assignment) work
        # identically on packed-along-last-axis tensors.
        self._key_indices = None
        self._key_norms = None
        self._value_indices = None
        self._value_norms = None

    # ------------------------------------------------------------------
    # Compression helpers
    # ------------------------------------------------------------------
    def _compress_keys(self, keys):
        ck = self.compressor.compress_keys(keys)
        if self._pack_indices:
            return pack_indices(ck.indices, self._key_bits), ck.norms
        return ck.indices, ck.norms

    def _compress_values(self, values):
        cv = self.compressor.compress_values(values)
        if self._pack_indices:
            return pack_indices(cv.indices, self._val_bits), cv.norms
        return cv.indices, cv.norms

    def _dequantize_keys(self, idx, norms):
        D = self.head_dim
        if self._pack_indices:
            idx = unpack_indices(idx, self._key_bits, D)
        return self.compressor.key_pq.dequantize(idx, norms)

    def _dequantize_values(self, idx, norms):
        D = self.head_dim
        if self._pack_indices:
            idx = unpack_indices(idx, self._val_bits, D)
        return self.compressor.value_pq.dequantize(idx, norms)

    # ------------------------------------------------------------------
    # Ring-buffer operations (mirror mlx_lm.models.cache.RotatingKVCache)
    # ------------------------------------------------------------------
    def _trim_buf(self, trim_size, v, append=None):
        if trim_size > 0:
            to_cat = [v[..., : self.keep, :], v[..., trim_size + self.keep :, :]]
        else:
            to_cat = [v]
        if append is not None:
            to_cat.append(append)
        return mx.concatenate(to_cat, axis=2)

    def _temporal_order(self, v):
        if v is None:
            return None
        if self._idx == v.shape[2]:
            return v
        elif self._idx < self.offset:
            return mx.concatenate(
                [
                    v[..., : self.keep, :],
                    v[..., self._idx :, :],
                    v[..., self.keep : self._idx, :],
                ],
                axis=2,
            )
        else:
            return v[..., : self._idx, :]

    def _update_concat(self, keys, values):
        new_k_idx, new_k_norms = self._compress_keys(keys)
        new_v_idx, new_v_norms = self._compress_values(values)

        if self._key_indices is None:
            self._key_indices = new_k_idx
            self._key_norms = new_k_norms
            self._value_indices = new_v_idx
            self._value_norms = new_v_norms
        else:
            self._key_indices = self._temporal_order(self._key_indices)
            self._key_norms = self._temporal_order(self._key_norms)
            self._value_indices = self._temporal_order(self._value_indices)
            self._value_norms = self._temporal_order(self._value_norms)
            self._idx = self._key_indices.shape[2]
            trim_size = self._idx - self.max_size + 1
            self._key_indices = self._trim_buf(trim_size, self._key_indices, new_k_idx)
            self._key_norms = self._trim_buf(trim_size, self._key_norms, new_k_norms)
            self._value_indices = self._trim_buf(
                trim_size, self._value_indices, new_v_idx)
            self._value_norms = self._trim_buf(
                trim_size, self._value_norms, new_v_norms)

        self.offset += keys.shape[2]
        self._idx = self._key_indices.shape[2]
        # After concat, buffer is already in temporal order. Return raw
        # dequantized view (sliced to populated length) — no reorder.
        return self._fetch(reorder=False)

    def _update_in_place(self, keys, values):
        B, n_kv_heads, S, D = keys.shape
        prev = self.offset

        # Compress first to get packed shapes/dtypes for buffer allocation.
        new_k_idx, new_k_norms = self._compress_keys(keys)
        new_v_idx, new_v_norms = self._compress_values(values)

        k_packed_dim = new_k_idx.shape[-1]
        norms_dim = new_k_norms.shape[-1]
        idx_dtype = new_k_idx.dtype
        norms_dtype = new_k_norms.dtype

        # Grow the buffer up to max_size in steps.
        if self._key_indices is None or (
            prev >= self._key_indices.shape[2]
            and self._key_indices.shape[2] < self.max_size
        ):
            new_size = min(self.step, self.max_size - prev)
            k_shape = (B, n_kv_heads, new_size, k_packed_dim)
            n_shape = (B, n_kv_heads, new_size, norms_dim)
            new_k = mx.zeros(k_shape, idx_dtype)
            new_kn = mx.zeros(n_shape, norms_dtype)
            if self._key_indices is not None:
                self._key_indices = mx.concatenate([self._key_indices, new_k], axis=2)
                self._key_norms = mx.concatenate([self._key_norms, new_kn], axis=2)
            else:
                self._key_indices, self._key_norms = new_k, new_kn
            v_packed_dim = new_v_idx.shape[-1]
            new_v = mx.zeros((B, n_kv_heads, new_size, v_packed_dim), idx_dtype)
            new_vn = mx.zeros(n_shape, norms_dtype)
            if self._value_indices is not None:
                self._value_indices = mx.concatenate(
                    [self._value_indices, new_v], axis=2)
                self._value_norms = mx.concatenate(
                    [self._value_norms, new_vn], axis=2)
            else:
                self._value_indices, self._value_norms = new_v, new_vn
            self._idx = prev

        # Trim if we overshot max_size (possible if buffer was grown via state assign).
        trim_size = self._key_indices.shape[2] - self.max_size
        if trim_size > 0:
            self._key_indices = self._trim_buf(trim_size, self._key_indices)
            self._key_norms = self._trim_buf(trim_size, self._key_norms)
            self._value_indices = self._trim_buf(trim_size, self._value_indices)
            self._value_norms = self._trim_buf(trim_size, self._value_norms)
            self._idx = self.max_size

        # Rotate: once the circular buffer is full, wrap back to `keep`.
        if self._idx == self.max_size:
            self._idx = self.keep

        # Assign at current write position.
        self._key_indices[..., self._idx : self._idx + S, :] = new_k_idx
        self._key_norms[..., self._idx : self._idx + S, :] = new_k_norms
        self._value_indices[..., self._idx : self._idx + S, :] = new_v_idx
        self._value_norms[..., self._idx : self._idx + S, :] = new_v_norms

        self.offset += S
        self._idx += S

        # Match upstream RotatingKVCache._update_in_place: return the raw
        # circular buffer (or a warmup-sized slice), not temporal-reordered.
        return self._fetch(reorder=False)

    def update_and_fetch(self, keys, values):
        if keys.shape[2] == 1:
            return self._update_in_place(keys, values)
        return self._update_concat(keys, values)

    def _fetch(self, reorder: bool = False):
        """Dequantize the populated window.

        Args:
            reorder: If True, reorder the circular buffer into temporal
                order before dequantization (used by `_update_concat`
                to stitch prompt+trim correctly). When False, mirror
                upstream `RotatingKVCache._update_in_place` which returns
                the raw buffer (attention consumes with `make_mask`
                handling the window/rotation).
        """
        k_idx = self._key_indices
        k_norms = self._key_norms
        v_idx = self._value_indices
        v_norms = self._value_norms

        if reorder:
            k_idx = self._temporal_order(k_idx)
            k_norms = self._temporal_order(k_norms)
            v_idx = self._temporal_order(v_idx)
            v_norms = self._temporal_order(v_norms)

        # Warmup: buffer may be larger than populated — slice to offset.
        if self.offset < k_idx.shape[2]:
            k_idx = k_idx[..., :self.offset, :]
            k_norms = k_norms[..., :self.offset, :]
            v_idx = v_idx[..., :self.offset, :]
            v_norms = v_norms[..., :self.offset, :]

        deq_keys = self._dequantize_keys(k_idx, k_norms)
        deq_values = self._dequantize_values(v_idx, v_norms)
        return deq_keys, deq_values

    # ------------------------------------------------------------------
    # Interface parity with mlx-lm RotatingKVCache
    # ------------------------------------------------------------------
    def size(self):
        return min(self.offset, self.max_size)

    def empty(self):
        return self._key_indices is None

    def is_trimmable(self):
        return self.offset < self.max_size

    def trim(self, n):
        n = min(self.offset, n)
        self.offset -= n
        self._idx -= n
        return n

    def make_mask(self, N, window_size=None, return_array=False):
        from mlx_lm.models.base import create_causal_mask
        if N > 1:
            window_size = window_size or self.max_size
            offset = min(self.max_size - 1, self.offset)
            if offset + N > window_size or return_array:
                return create_causal_mask(N, offset, window_size=window_size)
            return "causal"
        else:
            if window_size is None:
                return None
            if self.offset >= window_size and self.max_size > window_size:
                idx = self._idx
                if idx >= self.max_size:
                    idx = 0
                if self.offset < self.max_size:
                    mask_size = self.offset + 1
                else:
                    mask_size = self.max_size
                mask = mx.arange(mask_size) >= (mask_size - window_size)
                mask = mx.roll(mask, shift=idx + 1)
                return mask
            return None

    @property
    def state(self):
        if self._key_indices is None:
            return []
        return [
            self._key_indices, self._key_norms,
            self._value_indices, self._value_norms,
        ]

    @state.setter
    def state(self, v):
        if v is not None and v:
            (self._key_indices, self._key_norms,
             self._value_indices, self._value_norms) = v

    @property
    def meta_state(self):
        return tuple(map(str, (
            self.keep, self.max_size, self.offset, self._idx,
            self.turbo_bits, self.head_dim,
        )))

    @meta_state.setter
    def meta_state(self, v):
        self.keep = int(v[0])
        self.max_size = int(v[1])
        self.offset = int(v[2])
        self._idx = int(v[3])
        self.turbo_bits = float(v[4])
        self.head_dim = int(v[5])

    @property
    def nbytes(self):
        if self._key_indices is None:
            return 0
        total = self._key_indices.nbytes + self._key_norms.nbytes
        total += self._value_indices.nbytes + self._value_norms.nbytes
        return total
