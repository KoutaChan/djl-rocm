/* Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <torch/types.h>

#include <cstdint>
#include <vector>

namespace djl::pytorch {
// The CPU computes whole rows with at most block_triples (row, query, key) triples at a time.
torch::Tensor packed_relation_attention(const torch::Tensor& query, const torch::Tensor& key_value,
    const torch::Tensor& mask, const torch::Tensor& packed_codes, const torch::Tensor& table, int64_t heads,
    int64_t entries_per_segment, double scale, int64_t block_triples);

#if defined(DJL_USE_ROCM_KERNELS) || defined(DJL_USE_CUDA_KERNELS)
// The fused GPU kernels, one source for ROCm and CUDA. The forward pass keeps the probabilities [B,Q,H,K] and the
// FP32 output for the backward pass when save_backward is set.
struct PackedRelationForward {
  torch::Tensor output;
  torch::Tensor probabilities;
  torch::Tensor float_output;
};
PackedRelationForward packed_relation_forward(const torch::Tensor& query,
                                              const torch::Tensor& key_value,
                                              const torch::Tensor& mask,
                                              const torch::Tensor& codes,
                                              const torch::Tensor& table,
                                              int64_t heads, int64_t entries,
                                              double scale, bool save_backward);
std::vector<torch::Tensor> packed_relation_backward(
    const torch::Tensor& query, const torch::Tensor& key_value,
    const torch::Tensor& mask, const torch::Tensor& codes,
    const torch::Tensor& table, const torch::Tensor& probabilities,
    const torch::Tensor& float_output, const torch::Tensor& grad_output,
    int64_t heads, int64_t entries, double scale);
#endif
}  // namespace djl::pytorch
