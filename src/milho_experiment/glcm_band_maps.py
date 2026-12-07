"""Mapas locais de 18 descritores Haralick para NIR, RedEdge, Red e Green."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .pipeline.stage_03_attributes.hyperspectral_features import HARALICK_NAMES, _quantize

BANDS = {"NIR": 4, "RedEdge": 3, "Red": 2, "Green": 1}
LEVELS, WINDOW = 8, 5


def _entropy(p: torch.Tensor, dims) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(dims)


@torch.no_grad()
def maps_for_band(refl5: np.ndarray, band: str, device: str = "cpu") -> dict[str, np.ndarray]:
    """GLCM simétrica 5×5, oito níveis, offsets horizontal e vertical."""
    if band not in BANDS or refl5.ndim != 3 or refl5.shape[-1] != 5:
        raise ValueError("Esperado cubo H×W×5 e banda NIR/RedEdge/Red/Green")
    red, nir = refl5[..., 2], refl5[..., 4]
    mask_np = (nir-red)/(nir+red+1e-8) > .3
    if mask_np.sum() < 200:
        mask_np = np.ones(refl5.shape[:2], bool)
    q = torch.as_tensor(_quantize(refl5[..., BANDS[band]], mask_np, LEVELS), device=device, dtype=torch.long)
    mask = torch.as_tensor(mask_np, device=device)
    h, w = q.shape
    counts = torch.zeros((LEVELS**2, h, w), device=device)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = q[:h-dy, :w-dx], q[dy:, dx:]
        good = mask[:h-dy, :w-dx] & mask[dy:, dx:]
        codes = F.one_hot((a*LEVELS+b).reshape(-1), LEVELS**2).float()
        codes *= good.reshape(-1, 1)
        planes = torch.zeros((h, w, LEVELS**2), device=device)
        planes[:h-dy, :w-dx] = codes.reshape(h-dy, w-dx, -1)
        counts += F.avg_pool2d(planes.permute(2,0,1)[None], WINDOW, 1, WINDOW//2)[0] * WINDOW**2
    p = counts.reshape(LEVELS, LEVELS, h, w).permute(2,3,0,1)
    p = p+p.transpose(-1,-2)
    p = p/p.sum((-1,-2), keepdim=True).clamp_min(1e-12)
    v = torch.arange(LEVELS, device=device, dtype=p.dtype)
    i, j = torch.meshgrid(v, v, indexing="ij")
    px, py = p.sum(-1), p.sum(-2)
    mx, my = (px*v).sum(-1), (py*v).sum(-1)
    sx = (px*(v-mx[...,None]).square()).sum(-1).sqrt()
    sy = (py*(v-my[...,None]).square()).sum(-1).sqrt()
    diff = i-j
    ps = torch.stack([(p*((i+j)==k)).sum((-1,-2)) for k in range(2*LEVELS-1)], -1)
    pd = torch.stack([(p*(diff.abs()==k)).sum((-1,-2)) for k in range(LEVELS)], -1)
    hs = _entropy(ps,-1)
    hxy = _entropy(p,(-1,-2))
    prod = px[..., :, None]*py[..., None, :]
    hxy1 = -(p*prod.clamp_min(1e-12).log()).sum((-1,-2))
    hxy2 = _entropy(prod,(-1,-2))
    scaled = p/px.clamp_min(1e-12).sqrt()[..., :, None]/py.clamp_min(1e-12).sqrt()[..., None, :]
    eig = torch.linalg.eigvalsh(scaled @ scaled.transpose(-1,-2))
    contrast = (p*diff.square()).sum((-1,-2))
    z = i+j-mx[...,None,None]-my[...,None,None]
    ks = torch.arange(2*LEVELS-1,device=device,dtype=p.dtype)
    values = {
        "asm": p.square().sum((-1,-2)), "contrast": contrast,
        "correlation": ((p*i*j).sum((-1,-2))-mx*my)/(sx*sy+1e-12),
        "variance": (p*(i-mx[...,None,None]).square()).sum((-1,-2)),
        "idm": (p/(1+diff.square())).sum((-1,-2)),
        "sum_average": (ps*ks).sum(-1),
        "sum_variance": (ps*(ks-hs[...,None]).square()).sum(-1),
        "sum_entropy": hs, "entropy": hxy, "diff_entropy": _entropy(pd,-1),
        "imc1": (hxy-hxy1)/(torch.maximum(_entropy(px,-1),_entropy(py,-1))+1e-12),
        "imc2": (1-torch.exp(-2*(hxy2-hxy))).clamp_min(0).sqrt(),
        "mcc": eig[...,-2].clamp_min(0).sqrt(),
        "dissimilarity": (p*diff.abs()).sum((-1,-2)), "inertia": contrast,
        "cluster_shade": (p*z.pow(3)).sum((-1,-2)),
        "cluster_prominence": (p*z.pow(4)).sum((-1,-2)),
        "homogeneity": (p/(1+diff.abs())).sum((-1,-2)),
    }
    return {name: torch.nan_to_num(values[name]).masked_fill(~mask,0).cpu().numpy().astype(np.float32)
            for name in HARALICK_NAMES}
