# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mamba.spec_split_merge import (
    merge_batch_rows,
    merge_rows_spec,
    split_batch_rows,
    split_rows_compat,
    split_rows_spec,
)

# The GDN spec-decode shapes come from the A5 bs9 MTP profile: four draft
# (spec) positions per request against one decode/prefill position, a packed
# QKV row, per-head gate rows, and the recurrent attention output.
_SPLIT_MERGE_CASES = [
    pytest.param(27, 9, (4096,), id="qkv-bs9-mtp"),
    pytest.param(27, 9, (32,), id="gates-bs9-mtp"),
    pytest.param(9, 27, (32, 128), id="attn-out-bs9-mtp"),
    pytest.param(4, 0, (1024,), id="spec-only"),
    pytest.param(0, 5, (64,), id="non-spec-only"),
    pytest.param(1, 1, (1,), id="minimal"),
]


def _partition(num_tokens: int, num_spec: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    perm = torch.randperm(num_tokens, device=device)
    return perm[:num_spec].to(torch.int64), perm[num_spec:].to(torch.int64)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(("num_spec", "num_non_spec", "inner_shape"), _SPLIT_MERGE_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_spec_split_merge_round_trip_npu(num_spec, num_non_spec, inner_shape, dtype):
    """Split and merge are bit-exact inverses for a full token partition."""
    device = "npu"
    num_tokens = num_spec + num_non_spec
    source = torch.randn(num_tokens, *inner_shape, dtype=torch.float32).to(dtype).to(device)
    spec_indices, non_spec_indices = _partition(num_tokens, num_spec, device)

    spec_output, non_spec_output = split_rows_spec(source, spec_indices, non_spec_indices)
    assert torch.equal(spec_output, source.index_select(0, spec_indices))
    assert torch.equal(non_spec_output, source.index_select(0, non_spec_indices))

    merged = merge_rows_spec(spec_output, non_spec_output, spec_indices, non_spec_indices, num_tokens)
    assert merged.shape == source.shape
    # The indices partition the token range, so merging restores the source.
    assert torch.equal(merged, source)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(("num_spec", "num_non_spec", "inner_shape"), _SPLIT_MERGE_CASES)
def test_spec_split_merge_batch_helpers_npu(num_spec, num_non_spec, inner_shape):
    """The [1, num_tokens, ...] helpers match their index_select/index_copy_ pairs."""
    device = "npu"
    num_tokens = num_spec + num_non_spec
    tensor = torch.randn(1, num_tokens, *inner_shape, dtype=torch.bfloat16, device=device)
    spec_indices, non_spec_indices = _partition(num_tokens, num_spec, device)

    spec_output, non_spec_output = split_batch_rows(tensor, spec_indices, non_spec_indices)
    assert spec_output.shape == (1, num_spec, *inner_shape)
    assert non_spec_output.shape == (1, num_non_spec, *inner_shape)
    assert torch.equal(spec_output, tensor.index_select(1, spec_indices))
    assert torch.equal(non_spec_output, tensor.index_select(1, non_spec_indices))

    merged = merge_batch_rows(spec_output, non_spec_output, spec_indices, non_spec_indices, num_tokens)
    assert merged.shape == (num_tokens, *inner_shape)
    reference = torch.empty(1, num_tokens, *inner_shape, dtype=tensor.dtype, device=device)
    reference.index_copy_(1, spec_indices, spec_output)
    reference.index_copy_(1, non_spec_indices, non_spec_output)
    assert torch.equal(merged, reference[0])


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(("num_spec", "num_non_spec", "inner_shape"), _SPLIT_MERGE_CASES[:3])
def test_spec_split_merge_compat_dispatch_npu(num_spec, num_non_spec, inner_shape):
    """Row-contiguous inputs take the fused kernel; strided views stay correct."""
    device = "npu"
    num_tokens = num_spec + num_non_spec
    source = torch.randn(num_tokens, *inner_shape, dtype=torch.bfloat16, device=device)
    spec_indices, non_spec_indices = _partition(num_tokens, num_spec, device)

    spec_output, non_spec_output = split_rows_compat(source, spec_indices, non_spec_indices)
    assert torch.equal(spec_output, source.index_select(0, spec_indices))
    assert torch.equal(non_spec_output, source.index_select(0, non_spec_indices))

    # Column-strided projection views take the aten fallback path.
    strided = source[:, ::2]
    strided_spec, strided_non_spec = split_rows_compat(
        strided, spec_indices, non_spec_indices
    )
    assert torch.equal(strided_spec, strided.index_select(0, spec_indices))
    assert torch.equal(strided_non_spec, strided.index_select(0, non_spec_indices))
