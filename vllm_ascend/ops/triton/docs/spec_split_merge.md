# spec_split_merge

## Description

- **Function**: Splits the token rows of one tensor into spec (draft-verify) and non-spec segments in a single kernel launch, and merges such segments back into token order in a single launch. Used by the GDN attention spec-decode path to replace `index_select`/`index_copy_` pairs that each cost a host launch in the eager segment between graph replays.
- **Formula**: `split: spec_output[i] = source[spec_indices[i]]`, `non_spec_output[j] = source[non_spec_indices[j]]`; `merge` is the inverse scatter: `output[spec_indices[i]] = spec_source[i]`, `output[non_spec_indices[j]] = non_spec_source[j]`.
- **Algorithm flow** (processed row by row, independently): program row `r` below `num_spec` gathers/scatters through `spec_indices[r]`; rows at or above `num_spec` use `non_spec_indices[r - num_spec]`. Each row is copied in `SPEC_SPLIT_MERGE_BLOCK_SIZE` blocks over its flattened inner dimensions.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products

## Parameters

### `split_rows_spec(source, spec_indices, non_spec_indices) -> (spec_output, non_spec_output)`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| source | Input | Token rows to split | float16/bfloat16/float32 or any row-contiguous dtype | `[num_tokens, *inner_dims]`, contiguous rows |
| spec_indices | Input | Source row IDs of the spec segment | int32/int64 | 1D |
| non_spec_indices | Input | Source row IDs of the non-spec segment | int32/int64 | 1D |
| spec_output | Output | Freshly allocated spec rows | source dtype | `[len(spec_indices), *inner_dims]` |
| non_spec_output | Output | Freshly allocated non-spec rows | source dtype | `[len(non_spec_indices), *inner_dims]` |

### `merge_rows_spec(spec_source, non_spec_source, spec_indices, non_spec_indices, num_rows, out=None, dtype=None) -> out`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| spec_source | Input | Spec segment rows to scatter | float16/bfloat16/float32 (must match non_spec_source) | `[len(spec_indices), *inner_dims]`, contiguous rows |
| non_spec_source | Input | Non-spec segment rows to scatter | same as spec_source | `[len(non_spec_indices), *inner_dims]`, contiguous rows |
| spec_indices / non_spec_indices | Input | Destination row IDs | int32/int64 | 1D |
| num_rows | Input | Row count of the output | int | scalar |
| out | Output | Merge destination; allocated when omitted | dtype (default: spec_source dtype) | `[num_rows, *inner_dims]`, contiguous rows |
| return | Output | The merged tensor (same object as `out` when provided) | | |

The batch-shaped conveniences `split_rows_compat`, `split_batch_rows`, and `merge_batch_rows` wrap the two kernels for the GDN call sites: they keep the `[1, num_rows, ...]` layout of `index_select(1, ...)`/`index_copy_(1, ...)` and fall back to those aten ops when the flattened rows are not contiguous or the dtypes differ.

## Constraints

- Rows (`tensor[i]`) must be contiguous; only `tensor.stride(0)` may exceed the flattened row size (the same layout contract as `state_index.py`).
- Index values must be valid row IDs: below `source.shape[0]` for split, below `num_rows` for merge. Duplicate destination indices follow `index_copy_` ordering (later writes win), but callers use disjoint partitions.
- `merge_rows_spec` writes only indexed rows; an `out` buffer otherwise keeps uninitialized values, matching `torch.empty` + partial `index_copy_` semantics.
- Either segment may be empty (`len == 0`); with both empty no kernel is launched.
- Graph-mode support: the kernels are launched from the eager GDN segment (`eager_break_during_capture`) and are not registered in the JIT warmup registry, mirroring `aligned_indices.py`. Compilation happens on first use; production capture paths do not contain these launches.

## Origin and Differences

- **Origin**: developed from scratch; no upstream vLLM operator equivalent.
- **Differences**:
    - NPU adaptation for performance: replaces `index_select`/`index_copy_` (NPU `GatherV2`/`IndexPutV2`) pairs in the eager spec-decode segment. In an A5 bs9 MTP profile, `IndexPutV2` averaged about 50us per call at the merge site and was followed by about 236us/step of device idle across 2.5 calls/step; the GDN split/merge region contributed most of it.
    - One launch covers both segments and, for the batch conveniences, preserves the exact aten shapes so callers keep their downstream contracts.

## Test Cases

Single-operator accuracy tests compare bit-exact against `index_select`/`index_copy_` references (pure data movement) on the shapes the GDN model adopts in inference:

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mamba_spec_split_merge.py
```

CPU unit tests for the launch contract, validation, and aten fallbacks:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/ops/test_mamba_spec_split_merge.py
```

## Example

```python
from vllm_ascend.ops.triton.mamba.spec_split_merge import split_batch_rows, merge_batch_rows

# GDN spec-decode path: split full-token gating into spec/non-spec halves.
g_spec, g_non_spec = split_batch_rows(g, spec_token_indx, non_spec_token_indx)

# Merge the two attention outputs back into token order.
recurrent_out = merge_batch_rows(
    core_attn_out_spec, core_attn_out_non_spec,
    spec_token_indx, non_spec_token_indx, num_actual_tokens,
)
```
