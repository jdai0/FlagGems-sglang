"""Shape-specific Unlimited-OCR operators for MUSA."""

import torch
import triton
import triton.language as tl


@triton.jit
def ocr_op020_patchify(value, patches, S0: tl.constexpr, S1: tl.constexpr,
                       S2: tl.constexpr, S3: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    feature = tl.program_id(1) * 256 + tl.arange(0, 256)
    image, patch = row // 1600, row % 1600
    channel, position = feature // 256, feature % 256
    y = (patch // 40)[:, None] * 16 + (position // 16)[None, :]
    x = (patch % 40)[:, None] * 16 + (position % 16)[None, :]
    offset = image[:, None] * S0 + channel[None, :] * S1 + y * S2 + x * S3
    pixel = tl.load(value + offset)
    tl.store(patches + row[:, None] * 768 + feature[None, :], pixel)


@triton.jit
def ocr_op020_patch_projection(patches, weight, bias, output, LAST: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    result = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(768 // BK):
        feature = block * BK + k
        pixels = tl.load(patches + row[:, None] * 768 + feature[None, :])
        filters = tl.load(weight + feature[:, None] + column[None, :] * 768)
        result = tl.dot(pixels, filters, result)
    result += tl.load(bias + column).to(tl.float32)[None, :]
    if LAST:
        offset = row[:, None] * 768 + column[None, :]
    else:
        offset = (row // 1600)[:, None] * (768 * 1600) + column[None, :] * 1600 + (row % 1600)[:, None]
    tl.store(output + offset, result)


def sam_crop_projection(value, weight, bias, channels_last, rows=64, cols=64, warps=4):
    patches = torch.empty((25600, 768), dtype=value.dtype, device=value.device)
    ocr_op020_patchify[(1600, 3)](value, patches, *value.stride(), num_warps=4)
    packed_weight = weight.contiguous().view(768, 768)
    if channels_last:
        output = torch.empty((16, 40, 40, 768), device=value.device, dtype=value.dtype)
    else:
        output = torch.empty((16, 768, 40, 40), device=value.device, dtype=value.dtype)
    ocr_op020_patch_projection[(25600 // rows, 768 // cols)](
        patches, packed_weight, bias, output, channels_last, rows, cols, 64,
        num_warps=warps, num_stages=2,
    )
    if channels_last:
        return output
    return output.permute(0, 2, 3, 1)
