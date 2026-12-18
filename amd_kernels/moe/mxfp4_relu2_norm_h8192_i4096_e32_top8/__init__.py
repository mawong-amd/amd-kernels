# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 x MXFP4 routed experts, H 8192 I 4096 E 32 top 8: grouped GEMM1 + ReLU² + MXFP8 quant, GEMM2, and a
deterministic slot combine with each expert's output RMSNorm and the route weights; and the GEMM1 and GEMM2 of a
tensor-parallel rank's slice of every expert (``relu2_gemm1_mxfp8``, ``relu2_gemm2_mxfp8``)."""

from .host import ExpertWeights, mxfp4_experts, relu2_gemm1_mxfp8, relu2_gemm2_mxfp8, w2_shuffled_to_rows_

__all__ = ["ExpertWeights", "mxfp4_experts", "relu2_gemm1_mxfp8", "relu2_gemm2_mxfp8", "w2_shuffled_to_rows_"]
