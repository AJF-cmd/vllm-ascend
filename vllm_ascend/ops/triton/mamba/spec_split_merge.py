# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from __future__ import annotations

import math

import torch
from vllm.triton_utils import tl, triton

SPEC_SPLIT_MERGE_BLOCK_SIZE = 1024


@triton.jit
def _split_rows_spec_kernel(
    src_ptr,
    spec_indices_ptr,
    non_spec_indices_ptr,
    spec_output_ptr,
    non_spec_output_ptr,
    src_row_stride: tl.int64,
    spec_indices_stride,
    non_spec_indices_stride,
    spec_output_row_stride: tl.int64,
    non_spec_output_row_stride: tl.int64,
    row_size,
    num_spec,
    BLOCK_SIZE: tl.constexpr,
):
    part = tl.program_id(0)
    row = tl.program_id(1)
    offsets = part * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    # Rows below num_spec produce the spec segment, the remaining rows the
    # non-spec segment. Masked index loads keep each half inside its own
    # index array, so either segment may be empty.
    is_spec = row < num_spec
    is_non_spec = row >= num_spec
    spec_index = tl.load(
        spec_indices_ptr + row * spec_indices_stride,
        mask=is_spec,
        other=0,
    ).to(tl.int64)
    non_spec_index = tl.load(
        non_spec_indices_ptr + (row - num_spec) * non_spec_indices_stride,
        mask=is_non_spec,
        other=0,
    ).to(tl.int64)
    values = tl.load(
        src_ptr + tl.where(is_spec, spec_index, non_spec_index) * src_row_stride + offsets,
        mask=mask,
    )
    if is_spec:
        tl.store(spec_output_ptr + row * spec_output_row_stride + offsets, values, mask=mask)
    else:
        tl.store(
            non_spec_output_ptr + (row - num_spec) * non_spec_output_row_stride + offsets,
            values,
            mask=mask,
        )


@triton.jit
def _merge_rows_spec_kernel(
    spec_source_ptr,
    non_spec_source_ptr,
    spec_indices_ptr,
    non_spec_indices_ptr,
    output_ptr,
    spec_source_row_stride: tl.int64,
    non_spec_source_row_stride: tl.int64,
    spec_indices_stride,
    non_spec_indices_stride,
    output_row_stride: tl.int64,
    row_size,
    num_spec,
    BLOCK_SIZE: tl.constexpr,
):
    part = tl.program_id(0)
    row = tl.program_id(1)
    offsets = part * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    # The inverse of _split_rows_spec_kernel: source rows below num_spec come
    # from the spec segment and scatter through the spec indices, the rest
    # through the non-spec indices.
    is_spec = row < num_spec
    is_non_spec = row >= num_spec
    spec_index = tl.load(
        spec_indices_ptr + row * spec_indices_stride,
        mask=is_spec,
        other=0,
    ).to(tl.int64)
    non_spec_index = tl.load(
        non_spec_indices_ptr + (row - num_spec) * non_spec_indices_stride,
        mask=is_non_spec,
        other=0,
    ).to(tl.int64)
    if is_spec:
        values = tl.load(spec_source_ptr + row * spec_source_row_stride + offsets, mask=mask)
        tl.store(output_ptr + spec_index * output_row_stride + offsets, values, mask=mask)
    else:
        values = tl.load(
            non_spec_source_ptr + (row - num_spec) * non_spec_source_row_stride + offsets,
            mask=mask,
        )
        tl.store(output_ptr + non_spec_index * output_row_stride + offsets, values, mask=mask)


def _is_row_contiguous(tensor: torch.Tensor) -> bool:
    """Whether the flattened rows of ``tensor`` can feed the row kernels.

    Rows (``tensor[0]``, ``tensor[1]``, ...) must be contiguous and only
    ``tensor.stride(0)`` may exceed the flattened row size, mirroring the
    state-cache layout contract of ``state_index.py``.
    """
    row_size = math.prod(tensor.shape[1:])
    if row_size == 0 or tensor.shape[0] == 0:
        return True
    if tensor.stride(0) < row_size:
        return False
    return tensor[0].is_contiguous()


def _validate_indices(indices: torch.Tensor, name: str, reference: torch.Tensor) -> None:
    if indices.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape={tuple(indices.shape)}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must be int32 or int64, got {indices.dtype}")
    if indices.device != reference.device:
        raise ValueError(f"{name} and reference tensor must be on the same device")


def _validate_rows(tensor: torch.Tensor, name: str) -> int:
    """Validate the row layout contract and return the flattened row size."""
    if tensor.ndim < 1:
        raise ValueError(f"{name} must have at least 1 dimension, got {tensor.ndim}")
    row_size = math.prod(tensor.shape[1:])
    if tensor.shape[0] > 0 and row_size > 0:
        if tensor.stride(0) < row_size:
            raise ValueError(f"{name} stride(0) must be at least the flattened row size")
        if not tensor[0].is_contiguous():
            raise ValueError(f"each {name} row must be contiguous")
    return row_size


def split_rows_spec(
    source: torch.Tensor,
    spec_indices: torch.Tensor,
    non_spec_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split token rows of ``source`` into spec and non-spec outputs in one launch.

    Replaces the ``index_select`` pair ``source[spec_indices]`` and
    ``source[non_spec_indices]`` on the GDN spec-decode path, where each aten
    gather costs a host launch in the eager segment between graph replays.
    ``source`` has shape ``[num_tokens, *inner_dims]`` with contiguous rows;
    only ``source.stride(0)`` may exceed the flattened row size. Both index
    arrays must hold valid row IDs below ``source.shape[0]``. The outputs are
    freshly allocated with the source dtype and inner shape.
    """
    row_size = _validate_rows(source, "source")
    _validate_indices(spec_indices, "spec_indices", source)
    _validate_indices(non_spec_indices, "non_spec_indices", source)

    spec_output = torch.empty(
        (spec_indices.numel(), *source.shape[1:]),
        dtype=source.dtype,
        device=source.device,
    )
    non_spec_output = torch.empty(
        (non_spec_indices.numel(), *source.shape[1:]),
        dtype=source.dtype,
        device=source.device,
    )
    total_rows = spec_indices.numel() + non_spec_indices.numel()
    if total_rows == 0 or row_size == 0:
        return spec_output, non_spec_output

    grid = (triton.cdiv(row_size, SPEC_SPLIT_MERGE_BLOCK_SIZE), total_rows)
    _split_rows_spec_kernel[grid](
        source,
        spec_indices,
        non_spec_indices,
        spec_output,
        non_spec_output,
        source.stride(0),
        spec_indices.stride(0),
        non_spec_indices.stride(0),
        spec_output.stride(0),
        non_spec_output.stride(0),
        row_size,
        spec_indices.numel(),
        BLOCK_SIZE=SPEC_SPLIT_MERGE_BLOCK_SIZE,
        num_warps=8,
    )
    return spec_output, non_spec_output


def merge_rows_spec(
    spec_source: torch.Tensor,
    non_spec_source: torch.Tensor,
    spec_indices: torch.Tensor,
    non_spec_indices: torch.Tensor,
    num_rows: int,
    *,
    out: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Scatter spec and non-spec source rows back into token order in one launch.

    Replaces the ``out.index_copy_(0, spec_indices, spec_source)`` plus
    ``out.index_copy_(0, non_spec_indices, non_spec_source)`` pair, whose NPU
    IndexPutV2 implementation is slow in the eager GDN merge segment. Both
    sources must share dtype and inner dimensions. Only rows referenced by
    the index arrays are written, matching ``torch.empty`` plus partial
    ``index_copy_`` semantics: with a caller-provided ``out`` (or the freshly
    allocated default) unreferenced rows keep uninitialized values. Indices
    must be valid row IDs below ``num_rows``.
    """
    if not isinstance(num_rows, int) or num_rows < 0:
        raise ValueError(f"num_rows must be a non-negative integer, got {num_rows!r}")
    if spec_source.shape[1:] != non_spec_source.shape[1:]:
        raise ValueError(
            "spec_source and non_spec_source must share inner dimensions, got "
            f"{tuple(spec_source.shape[1:])} and {tuple(non_spec_source.shape[1:])}"
        )
    if spec_source.dtype != non_spec_source.dtype:
        raise ValueError(
            "spec_source and non_spec_source must share dtype, got "
            f"{spec_source.dtype} and {non_spec_source.dtype}; cast before merging"
        )
    row_size = _validate_rows(spec_source, "spec_source")
    _validate_rows(non_spec_source, "non_spec_source")
    _validate_indices(spec_indices, "spec_indices", spec_source)
    _validate_indices(non_spec_indices, "non_spec_indices", spec_source)

    if out is None:
        out = torch.empty(
            (num_rows, *spec_source.shape[1:]),
            dtype=spec_source.dtype if dtype is None else dtype,
            device=spec_source.device,
        )
    else:
        if out.shape[1:] != spec_source.shape[1:]:
            raise ValueError(
                f"out inner shape must be {tuple(spec_source.shape[1:])}, got {tuple(out.shape[1:])}"
            )
        if out.shape[0] != num_rows:
            raise ValueError(f"out must have {num_rows} rows, got {out.shape[0]}")
        if out.device != spec_source.device:
            raise ValueError("out and sources must be on the same device")
        if dtype is not None and out.dtype != dtype:
            raise ValueError(f"out must have dtype {dtype}, got {out.dtype}")
        _validate_rows(out, "out")

    total_rows = spec_indices.numel() + non_spec_indices.numel()
    if total_rows == 0 or row_size == 0:
        return out

    grid = (triton.cdiv(row_size, SPEC_SPLIT_MERGE_BLOCK_SIZE), total_rows)
    _merge_rows_spec_kernel[grid](
        spec_source,
        non_spec_source,
        spec_indices,
        non_spec_indices,
        out,
        spec_source.stride(0),
        non_spec_source.stride(0),
        spec_indices.stride(0),
        non_spec_indices.stride(0),
        out.stride(0),
        row_size,
        spec_indices.numel(),
        BLOCK_SIZE=SPEC_SPLIT_MERGE_BLOCK_SIZE,
        num_warps=8,
    )
    return out


def split_rows_compat(
    source: torch.Tensor,
    spec_indices: torch.Tensor,
    non_spec_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``split_rows_spec`` with an aten fallback for non row-contiguous sources.

    Projection outputs feeding the GDN spec path are normally row contiguous,
    so the fused kernel runs. Column-strided views cannot feed the row
    kernels and fall back to the ``index_select`` pair instead of forcing a
    extra ``.contiguous()`` copy.
    """
    if _is_row_contiguous(source):
        return split_rows_spec(source, spec_indices, non_spec_indices)
    return source.index_select(0, spec_indices), source.index_select(0, non_spec_indices)


def split_batch_rows(
    tensor: torch.Tensor,
    spec_indices: torch.Tensor,
    non_spec_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a ``[1, num_tokens, *inner_dims]`` tensor along its token dim in one launch.

    Returns ``[1, num_spec, *inner_dims]`` and ``[1, num_non_spec, *inner_dims]``
    outputs, matching the ``index_select(1, ...)`` pair it replaces. Falls back
    to ``index_select`` when the flattened rows are not contiguous, e.g. for
    strided gating views.
    """
    if tensor.ndim < 2 or tensor.shape[0] != 1:
        raise ValueError(
            f"tensor must be [1, num_tokens, ...], got shape={tuple(tensor.shape)}"
        )
    rows = tensor[0]
    if _is_row_contiguous(rows):
        spec_output, non_spec_output = split_rows_spec(rows, spec_indices, non_spec_indices)
        return spec_output.unsqueeze(0), non_spec_output.unsqueeze(0)
    return tensor.index_select(1, spec_indices), tensor.index_select(1, non_spec_indices)


def merge_batch_rows(
    spec_source: torch.Tensor,
    non_spec_source: torch.Tensor,
    spec_indices: torch.Tensor,
    non_spec_indices: torch.Tensor,
    num_rows: int,
) -> torch.Tensor:
    """Merge ``[1, num_spec, ...]`` and ``[1, num_non_spec, ...]`` outputs into token order.

    Returns a ``[num_rows, *inner_dims]`` tensor that replaces the
    ``torch.empty`` buffer plus the two ``index_copy_(1, ...)`` calls of the
    GDN spec-decode merge. Falls back to the aten pair when the flattened
    rows are not contiguous or the dtypes differ (``index_copy_`` casts).
    """
    if spec_source.ndim < 3 or spec_source.shape[0] != 1:
        raise ValueError(
            f"spec_source must be [1, num_spec, ...], got shape={tuple(spec_source.shape)}"
        )
    if non_spec_source.ndim != spec_source.ndim or non_spec_source.shape[0] != 1:
        raise ValueError(
            f"non_spec_source must be [1, num_non_spec, ...], got shape={tuple(non_spec_source.shape)}"
        )
    if spec_source.shape[2:] != non_spec_source.shape[2:]:
        raise ValueError(
            "spec_source and non_spec_source must share inner dimensions, got "
            f"{tuple(spec_source.shape[2:])} and {tuple(non_spec_source.shape[2:])}"
        )
    spec_rows = spec_source[0]
    non_spec_rows = non_spec_source[0]
    if (
        spec_rows.dtype == non_spec_rows.dtype
        and _is_row_contiguous(spec_rows)
        and _is_row_contiguous(non_spec_rows)
    ):
        merged = merge_rows_spec(
            spec_rows,
            non_spec_rows,
            spec_indices,
            non_spec_indices,
            num_rows,
            dtype=non_spec_rows.dtype,
        )
        return merged.view(num_rows, *spec_source.shape[2:])
    merged_out = torch.empty(
        (1, num_rows, *spec_source.shape[2:]),
        dtype=non_spec_source.dtype,
        device=non_spec_source.device,
    )
    merged_out.index_copy_(1, spec_indices, spec_source)
    merged_out.index_copy_(1, non_spec_indices, non_spec_source)
    return merged_out[0]
