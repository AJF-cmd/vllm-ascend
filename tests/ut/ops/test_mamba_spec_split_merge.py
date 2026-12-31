# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.ops.triton.mamba import spec_split_merge


class _SplitKernelReference:
    """CPU stand-in for ``_split_rows_spec_kernel`` mirroring its launch
    contract: the grid, positional strides, and the row partition by num_spec."""

    def __init__(self):
        self.launches: list[dict] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append({"grid": grid, "args": args, "kwargs": kwargs})
            source, spec_indices, non_spec_indices, spec_output, non_spec_output = args[:5]
            num_spec = args[11]
            for row in range(num_spec):
                spec_output[row] = source[int(spec_indices[row])]
            for row in range(non_spec_indices.numel()):
                non_spec_output[row] = source[int(non_spec_indices[row])]

        return launch


class _MergeKernelReference:
    """CPU stand-in for ``_merge_rows_spec_kernel``."""

    def __init__(self):
        self.launches: list[dict] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append({"grid": grid, "args": args, "kwargs": kwargs})
            spec_source, non_spec_source, spec_indices, non_spec_indices, out = args[:5]
            num_spec = args[11]
            for row in range(num_spec):
                out[int(spec_indices[row])] = spec_source[row]
            for row in range(non_spec_indices.numel()):
                out[int(non_spec_indices[row])] = non_spec_source[row]

        return launch


def _partition(num_tokens: int, num_spec: int) -> tuple[torch.Tensor, torch.Tensor]:
    perm = torch.randperm(num_tokens)
    return perm[:num_spec].to(torch.int64), perm[num_spec:].to(torch.int64)


@pytest.mark.parametrize(
    ("num_spec", "num_non_spec", "inner_shape"),
    [
        (3, 5, (16,)),
        (27, 9, (4096,)),
        (9, 27, (32, 128)),
        (4, 0, (64,)),
        (0, 5, (64,)),
        (2, 2, ()),
    ],
)
def test_split_rows_spec_matches_index_select(monkeypatch, num_spec, num_non_spec, inner_shape):
    kernel = _SplitKernelReference()
    monkeypatch.setattr(spec_split_merge, "_split_rows_spec_kernel", kernel)
    num_tokens = num_spec + num_non_spec
    source = torch.randn(num_tokens, *inner_shape)
    spec_indices, non_spec_indices = _partition(num_tokens, num_spec)

    spec_output, non_spec_output = spec_split_merge.split_rows_spec(
        source, spec_indices, non_spec_indices
    )

    assert torch.equal(spec_output, source.index_select(0, spec_indices))
    assert torch.equal(non_spec_output, source.index_select(0, non_spec_indices))
    assert spec_output.shape == (num_spec, *inner_shape)
    assert non_spec_output.shape == (num_non_spec, *inner_shape)

    num_rows = num_spec + num_non_spec
    row_size = 1
    for dim in inner_shape:
        row_size *= dim
    if num_rows == 0 or row_size == 0:
        assert kernel.launches == []
    else:
        assert len(kernel.launches) == 1
        launch = kernel.launches[0]
        expected_blocks = (row_size + spec_split_merge.SPEC_SPLIT_MERGE_BLOCK_SIZE - 1) // (
            spec_split_merge.SPEC_SPLIT_MERGE_BLOCK_SIZE
        )
        assert launch["grid"] == (expected_blocks, num_rows)
        # Positional strides must describe the flattened row layout.
        assert launch["args"][5:10] == (
            source.stride(0),
            spec_indices.stride(0),
            non_spec_indices.stride(0),
            spec_output.stride(0),
            non_spec_output.stride(0),
        )
        assert launch["args"][10] == row_size
        assert launch["args"][11] == num_spec


@pytest.mark.parametrize(
    ("num_spec", "num_non_spec", "inner_shape"),
    [
        (3, 5, (16,)),
        (27, 9, (4096,)),
        (9, 27, (32, 128)),
        (4, 0, (64,)),
        (0, 5, (64,)),
    ],
)
def test_merge_rows_spec_matches_index_copy(monkeypatch, num_spec, num_non_spec, inner_shape):
    kernel = _MergeKernelReference()
    monkeypatch.setattr(spec_split_merge, "_merge_rows_spec_kernel", kernel)
    num_rows = num_spec + num_non_spec
    spec_source = torch.randn(num_spec, *inner_shape)
    non_spec_source = torch.randn(num_non_spec, *inner_shape)
    spec_indices, non_spec_indices = _partition(num_rows, num_spec)

    merged = spec_split_merge.merge_rows_spec(
        spec_source, non_spec_source, spec_indices, non_spec_indices, num_rows
    )

    reference = torch.empty(num_rows, *inner_shape)
    reference.index_copy_(0, spec_indices, spec_source)
    reference.index_copy_(0, non_spec_indices, non_spec_source)
    assert torch.equal(merged, reference)

    # A caller-provided buffer is written in place.
    out = torch.full((num_rows, *inner_shape), -7.0)
    returned = spec_split_merge.merge_rows_spec(
        spec_source, non_spec_source, spec_indices, non_spec_indices, num_rows, out=out
    )
    assert returned is out
    assert torch.equal(out, reference)
    # Two wrapper calls ran (allocated and provided out); the contract check
    # targets the second launch, which used the caller-provided buffer.
    if num_rows > 0 and all(inner_shape):
        assert len(kernel.launches) == 2
        launch = kernel.launches[-1]
        assert launch["args"][5:10] == (
            spec_source.stride(0),
            non_spec_source.stride(0),
            spec_indices.stride(0),
            non_spec_indices.stride(0),
            out.stride(0),
        )


def test_split_rows_spec_rejects_invalid_inputs():
    source = torch.randn(6, 4)
    spec_indices, non_spec_indices = _partition(6, 2)
    with pytest.raises(ValueError, match="1D"):
        spec_split_merge.split_rows_spec(source, spec_indices.unsqueeze(0), non_spec_indices)
    with pytest.raises(TypeError, match="int32 or int64"):
        spec_split_merge.split_rows_spec(source, spec_indices.to(torch.float32), non_spec_indices)
    with pytest.raises(ValueError, match="contiguous"):
        # Column-strided rows cannot feed the row kernels.
        spec_split_merge.split_rows_spec(source[:, ::2], spec_indices, non_spec_indices)
    with pytest.raises(ValueError, match="stride"):
        # A transposed view has stride(0) below the flattened row size.
        spec_split_merge.split_rows_spec(source.t(), spec_indices, non_spec_indices)


def test_merge_rows_spec_rejects_mismatched_inputs():
    spec_source = torch.randn(2, 4)
    non_spec_source = torch.randn(3, 4)
    spec_indices, non_spec_indices = _partition(5, 2)
    with pytest.raises(ValueError, match="inner dimensions"):
        spec_split_merge.merge_rows_spec(
            spec_source, torch.randn(3, 5), spec_indices, non_spec_indices, 5
        )
    with pytest.raises(ValueError, match="dtype"):
        spec_split_merge.merge_rows_spec(
            spec_source, non_spec_source.to(torch.float16), spec_indices, non_spec_indices, 5
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        spec_split_merge.merge_rows_spec(spec_source, non_spec_source, spec_indices, non_spec_indices, -1)
    with pytest.raises(ValueError, match="rows"):
        spec_split_merge.merge_rows_spec(
            spec_source,
            non_spec_source,
            spec_indices,
            non_spec_indices,
            5,
            out=torch.empty(4, 4),
        )


def test_split_rows_compat_falls_back_on_strided_rows(monkeypatch):
    kernel = _SplitKernelReference()
    monkeypatch.setattr(spec_split_merge, "_split_rows_spec_kernel", kernel)
    source = torch.randn(6, 4)[:, ::2]
    spec_indices, non_spec_indices = _partition(6, 2)

    spec_output, non_spec_output = spec_split_merge.split_rows_compat(
        source, spec_indices, non_spec_indices
    )

    # The strided source must take the aten fallback, not the row kernel.
    assert kernel.launches == []
    assert torch.equal(spec_output, source.index_select(0, spec_indices))
    assert torch.equal(non_spec_output, source.index_select(0, non_spec_indices))


@pytest.mark.parametrize("inner_shape", [(8,), (4, 2)])
def test_split_batch_rows_keeps_leading_dim(monkeypatch, inner_shape):
    kernel = _SplitKernelReference()
    monkeypatch.setattr(spec_split_merge, "_split_rows_spec_kernel", kernel)
    tensor = torch.randn(1, 6, *inner_shape)
    spec_indices, non_spec_indices = _partition(6, 2)

    spec_output, non_spec_output = spec_split_merge.split_batch_rows(
        tensor, spec_indices, non_spec_indices
    )

    assert spec_output.shape == (1, 2, *inner_shape)
    assert non_spec_output.shape == (1, 4, *inner_shape)
    assert torch.equal(spec_output, tensor.index_select(1, spec_indices))
    assert torch.equal(non_spec_output, tensor.index_select(1, non_spec_indices))
    assert len(kernel.launches) == 1

    # A batch-dim layout violation is a programming error, not a fallback.
    with pytest.raises(ValueError, match=r"\[1, num_tokens"):
        spec_split_merge.split_batch_rows(torch.randn(6, 4), spec_indices, non_spec_indices)


@pytest.mark.parametrize("inner_shape", [(8,), (4, 2)])
def test_merge_batch_rows_matches_index_copy_pair(monkeypatch, inner_shape):
    kernel = _MergeKernelReference()
    monkeypatch.setattr(spec_split_merge, "_merge_rows_spec_kernel", kernel)
    spec_source = torch.randn(1, 2, *inner_shape)
    non_spec_source = torch.randn(1, 4, *inner_shape)
    spec_indices, non_spec_indices = _partition(6, 2)

    merged = spec_split_merge.merge_batch_rows(
        spec_source, non_spec_source, spec_indices, non_spec_indices, 6
    )

    assert merged.shape == (6, *inner_shape)
    reference = torch.empty(1, 6, *inner_shape)
    reference.index_copy_(1, spec_indices, spec_source)
    reference.index_copy_(1, non_spec_indices, non_spec_source)
    assert torch.equal(merged, reference[0])
    assert len(kernel.launches) == 1

    # Strided rows fall back to the aten pair with identical results.
    strided = torch.randn(1, 6, *inner_shape)[:, :, ::2]
    with pytest.raises(ValueError, match=r"\[1, num_spec"):
        spec_split_merge.merge_batch_rows(
            torch.randn(6, *inner_shape), non_spec_source, spec_indices, non_spec_indices, 6
        )
    kernel.launches.clear()
    merged = spec_split_merge.merge_batch_rows(
        strided[:, :2], strided[:, 2:], spec_indices, non_spec_indices, 6
    )
    assert kernel.launches == []
    assert merged.shape == (6, *strided.shape[2:])
