"""
models/sonata_seg.py -- fine-tune a segmentation head on the SONATA
pre-trained Point Transformer V3 encoder (Meta AI, CVPR 2025 Highlight).

Why this model: SONATA was pre-trained WITHOUT labels on 140k point clouds
and is specifically strong when you have very little labeled data -- our
situation (64 scans). We freeze the backbone and train only a small head.

!! LICENSE WARNING !!
  SONATA *code* is Apache-2.0 (fine), but the released pre-trained
  *weights* are CC-BY-NC 4.0 -> NON-COMMERCIAL ONLY. Use this model as a
  research probe ("how much would self-supervised pretraining buy us?"),
  NOT in a commercial deliverable. See README section "Licenses".

Environment (Linux or Windows+WSL2 recommended; see README):
  pip install spconv-cu<ver> torch-scatter huggingface_hub timm
  flash-attn is OPTIONAL -- this file automatically falls back to the
  official no-flash config (enc_patch_size=1024, enable_flash=False).
  Install sonata itself:  git clone https://github.com/facebookresearch/sonata
                          cd sonata && python setup.py install

This wrapper follows the official demo (demo/2_sem_seg.py) and README of
https://github.com/facebookresearch/sonata verbatim where it matters:
data dict format, sonata.load(), transform.default(), the pooling_parent /
pooling_inverse un-pooling loop, and feat[point.inverse] up-casting.
"""

import numpy as np
import torch
import torch.nn as nn

try:
    import sonata
    SONATA_AVAILABLE = True
except ImportError:
    sonata = None
    SONATA_AVAILABLE = False

try:
    import flash_attn  # noqa: F401
    FLASH = True
except ImportError:
    FLASH = False

try:
    import open3d as o3d
except ImportError:
    o3d = None


def require_sonata():
    if not SONATA_AVAILABLE:
        raise ImportError(
            "The 'sonata' package is not installed. Follow the header of "
            "models/sonata_seg.py or README section 'SONATA setup'. "
            "(Tip: run everything else with --model edgeconv meanwhile.)")


def load_backbone(device="cuda", download_root=None):
    """Load the pre-trained SONATA encoder (a PTv3). Falls back to the
    official no-flash-attention config when flash_attn is unavailable."""
    require_sonata()
    kwargs = {"repo_id": "facebook/sonata"}
    if download_root:
        kwargs["download_root"] = download_root
    if FLASH:
        model = sonata.load("sonata", **kwargs)
    else:
        custom_config = dict(
            enc_patch_size=[1024 for _ in range(5)],  # official fallback
            enable_flash=False,
        )
        model = sonata.load("sonata", custom_config=custom_config, **kwargs)
    return model.to(device)


def default_transform():
    """Official inference transform (CenterShift, GridSample 0.02 m, ...)."""
    require_sonata()
    return sonata.transform.default()


class SegHead(nn.Module):
    """Small MLP head on top of the concatenated multi-scale SONATA features.
    Input size depends on the backbone config, so we lazily infer it."""

    def __init__(self, num_classes: int = 2, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyLinear(hidden), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def estimate_normals(xyz: np.ndarray, knn: int = 16) -> np.ndarray:
    """SONATA expects per-point normals; iPhone-LiDAR LAS files usually
    don't have them, so estimate with Open3D (oriented to +z: scans look
    down on the pile, so 'up' is a sane consistent orientation)."""
    if o3d is None:
        raise ImportError("open3d is required to estimate normals: pip install open3d")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn))
    pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))
    return np.asarray(pcd.normals, dtype=np.float32)


def build_point_dict(xyz, rgb=None, label=None, normal=None):
    """Assemble the input dict in the exact format the SONATA repo documents:
    {"coord": (N,3), "color": (N,3), "normal": (N,3), "segment": (N,)}."""
    if normal is None:
        normal = estimate_normals(xyz)
    if rgb is None:
        # No colors in the scan -> neutral gray. RGB input is recommended
        # if your LAS files have it (convert with --with-rgb).
        rgb = np.full_like(xyz, 127.5, dtype=np.float32)
    else:
        rgb = (rgb * 255.0).astype(np.float32)  # our npy stores rgb in [0,1]
    point = {"coord": xyz.astype(np.float32),
             "color": rgb,
             "normal": normal.astype(np.float32)}
    if label is not None:
        point["segment"] = label.astype(np.int64)
    return point


def encode_full_resolution(backbone, point: dict, device="cuda",
                           grad: bool = False):
    """Run the encoder and map hierarchical features back to the transformed
    (grid-sampled) resolution. This is copied from the official demo:
    un-pool with pooling_parent/pooling_inverse, concatenating scales.

    Returns (feat, point) where feat is (M, C) for the M grid-sampled points
    and point still holds 'inverse' (map back to original N points) and
    'segment' if labels were provided.
    """
    for key in point.keys():
        if isinstance(point[key], torch.Tensor):
            point[key] = point[key].to(device, non_blocking=True)
    ctx = torch.enable_grad() if grad else torch.inference_mode()
    with ctx:
        out = backbone(point)
        while "pooling_parent" in out.keys():
            assert "pooling_inverse" in out.keys()
            parent = out.pop("pooling_parent")
            inverse = out.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, out.feat[inverse]], dim=-1)
            out = parent
    return out.feat, out


def upcast_to_original(values: torch.Tensor, point) -> torch.Tensor:
    """Map grid-sampled per-point values back to the original point count,
    using the 'inverse' index produced by GridSample (official method)."""
    return values[point.inverse]
