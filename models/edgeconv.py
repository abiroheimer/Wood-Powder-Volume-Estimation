"""
models/edgeconv.py -- DGCNN-style EdgeConv segmentation network.

Implemented from scratch in ~150 lines of pure PyTorch (no custom CUDA ops,
no compiled extensions) so it runs natively on Windows with any CUDA torch.

Role in this project: the "always works" model. It validates the whole
pipeline end to end (data -> training -> eval -> volume) before anyone
fights with heavier model environments, and it doubles as an extra data
point in the model comparison (DGCNN, Wang et al. 2019, dynamic graph CNN).

Architecture (segmentation variant of DGCNN):
  3 x EdgeConv(k=20) -> concat -> 1x1 conv to 1024 global feature (max pool)
  -> concat[global, local1..3] -> MLP 512 -> 256 -> dropout -> 2 classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """x: (B, N, C) -> indices of the k nearest neighbours (B, N, k).
    Uses torch.cdist; for N = 4096 the (B, N, N) distance matrix is ~64 MB
    per sample in fp32, which is fine on any modern GPU."""
    dist = torch.cdist(x, x)                      # (B, N, N)
    k = min(k + 1, x.shape[1])
    idx = dist.topk(k, dim=-1, largest=False).indices[..., 1:]  # drop self
    return idx


def graph_feature(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Build EdgeConv input: for every point i and neighbour j return
    concat(x_j - x_i, x_i).  x: (B, N, C) -> (B, 2C, N, k)."""
    B, N, C = x.shape
    k = idx.shape[-1]
    batch_offset = torch.arange(B, device=x.device).view(-1, 1, 1) * N
    flat = (idx + batch_offset).reshape(-1)                # (B*N*k,)
    neigh = x.reshape(B * N, C)[flat].view(B, N, k, C)     # (B, N, k, C)
    center = x.unsqueeze(2).expand(-1, -1, k, -1)          # (B, N, k, C)
    feat = torch.cat([neigh - center, center], dim=-1)     # (B, N, k, 2C)
    return feat.permute(0, 3, 1, 2).contiguous()           # (B, 2C, N, k)


class EdgeConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int):
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(2 * in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x, knn_source=None):
        """x: (B, N, C). knn_source: tensor used to pick neighbours
        (xyz for the first block, features for later blocks = 'dynamic')."""
        idx = knn(knn_source if knn_source is not None else x, self.k)
        y = self.conv(graph_feature(x, idx))     # (B, out, N, k)
        return y.max(dim=-1).values.transpose(1, 2)  # (B, N, out)


class EdgeConvSeg(nn.Module):
    """Binary per-point segmentation network.

    forward(xyz, feats) with xyz (B, N, 3) normalized coordinates and feats
    (B, N, F) optional extra per-point features (e.g. RGB, F may be 0).
    Returns logits (B, N, num_classes).
    """

    def __init__(self, extra_feats: int = 0, k: int = 20,
                 num_classes: int = 2, dropout: float = 0.4):
        super().__init__()
        self.ec1 = EdgeConvBlock(3 + extra_feats, 64, k)
        self.ec2 = EdgeConvBlock(64, 64, k)
        self.ec3 = EdgeConvBlock(64, 64, k)
        self.global_conv = nn.Sequential(
            nn.Conv1d(192, 1024, 1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
        )
        self.head = nn.Sequential(
            nn.Conv1d(1024 + 192, 512, 1, bias=False),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 256, 1, bias=False),
            nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Conv1d(256, num_classes, 1),
        )

    def forward(self, xyz: torch.Tensor, feats: torch.Tensor = None):
        x = xyz if (feats is None or feats.shape[-1] == 0) \
            else torch.cat([xyz, feats], dim=-1)
        f1 = self.ec1(x, knn_source=xyz)   # neighbours in coordinate space
        f2 = self.ec2(f1)                  # dynamic: neighbours in feature space
        f3 = self.ec3(f2)
        local = torch.cat([f1, f2, f3], dim=-1)          # (B, N, 192)
        g = self.global_conv(local.transpose(1, 2))       # (B, 1024, N)
        g = g.max(dim=-1, keepdim=True).values            # (B, 1024, 1)
        g = g.expand(-1, -1, xyz.shape[1])                 # (B, 1024, N)
        h = torch.cat([g, local.transpose(1, 2)], dim=1)   # (B, 1216, N)
        return self.head(h).transpose(1, 2)                # (B, N, classes)


if __name__ == "__main__":  # quick shape self-test
    net = EdgeConvSeg(extra_feats=0)
    out = net(torch.randn(2, 1024, 3), torch.zeros(2, 1024, 0))
    print("logits:", tuple(out.shape))  # (2, 1024, 2)
