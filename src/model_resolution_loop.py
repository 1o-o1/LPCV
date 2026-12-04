"""Resolution loop (--mode mrloop): one ViT weight set run at increasing input resolutions with an
early exit (class MRLoop).

The model is one timm ViT with dynamic_img_size=True, the same model as in single mode. A pass at
resolution r is the plain timm forward of the image at r. timm resamples the 224 position embedding
to the r/16 grid at run time, as single mode does at 176 or 192. At 224 nothing is resampled, so the
224 pass equals the plain timm forward. All passes share every weight, the final norm and the head.

Inference loop: run the pass at the lowest resolution. Exit if max softmax >= threshold. Otherwise
run the next resolution with the same weights. The last pass is at 224. Nothing is carried between
passes.
"""
import torch
import torch.nn as nn

from model_two_pass import create_vit

FULL_RES = 224
CHAIN3 = (160, 192, 224)  # evaluated when the run was trained on both 160 and 192


def check_mr_res(res):
    rs = [int(r) for r in res]
    if not rs or len(set(rs)) != len(rs) or any(r % 16 or r < 16 or r >= FULL_RES for r in rs):
        raise ValueError(f"--mr-res must be distinct multiples of 16 below {FULL_RES}, got {res}")
    return sorted(rs)


def chains(mr_res):
    """Exit chains evaluated for a run trained on mr_res: every r -> 224, plus 160 -> 192 -> 224."""
    rs = check_mr_res(mr_res)
    out = [(r, FULL_RES) for r in rs]
    if set(CHAIN3[:-1]) <= set(rs):
        out.append(CHAIN3)
    return out


class MRLoop(nn.Module):
    def __init__(self, arch="vit_tiny_patch16_224", num_classes=45):
        super().__init__()
        self.vit = create_vit(arch, num_classes)

    def load_vit(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.vit.load_state_dict(st.get("model", st), strict=True)

    def single(self, x):
        """One pass at the resolution of x (same call as single mode)."""
        return self.vit(x)

    def forward(self, x_full, x_low):
        """Training: (logits at 224, logits at the low resolution), two separate passes."""
        return self.vit(x_full), self.vit(x_low)
