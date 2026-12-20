# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 2 draft_lm_head: pads <=5 rows to 6 on gfx90a so rocBLAS skips slow wvSplitK."""

import torch
from vllm.models.deepseek_v41.amd.ops import enabled


def compute_logits(logits_processor, lm_head, normed: torch.Tensor):
    rows = normed.shape[0]
    if not (1 <= rows <= 5):
        return logits_processor(lm_head, normed)
    from vllm.platforms.rocm import on_gfx90a

    gfx90a_tp8 = on_gfx90a() and tuple(lm_head.weight.shape) == (16160, 5120)
    if not (enabled() or gfx90a_tp8):
        return logits_processor(lm_head, normed)
    padded = torch.nn.functional.pad(normed, (0, 0, 0, 6 - rows))
    logits = logits_processor(lm_head, padded)
    return None if logits is None else logits[:rows]
