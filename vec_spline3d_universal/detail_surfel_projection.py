"""Depth-tested splatting of an unoriented line field at a novel pose."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn.functional import normalize


class DetailSurfelProjector:
    names = ("crease", "valley", "groove", "albedo", "contour")

    def __init__(self, field, device="cpu"):
        self.device = device
        self.margin = 2.5*field.p_med
        self.points = self.tensor(field.position_xyz)
        self.tangent = self.tensor(field.edge_tangent_xyz)
        self.weight = self.tensor(field.support_ratio * field.tangent_coherence * ~field.is_junction)
        self.scores = self.tensor(np.stack([getattr(field, k, np.zeros_like(field.support_ratio))
                                            for k in self.names], axis=1))
        self.offset = torch.cartesian_prod(*[torch.arange(-2, 3, device=device)]*2)

    def tensor(self, a):
        return torch.tensor(a, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def project(self, cam, geom_buf, return_channels: bool = False):
        h, w = geom_buf.depth.shape
        zbuf = self.tensor(np.ascontiguousarray(geom_buf.depth))
        pose = self.tensor(cam.w2c)
        pts = self.points @ pose[:3, :3].T + pose[:3, 3]
        t = self.tangent @ pose[:3, :3].T
        z = pts[:, 2]
        ray = pts[:, :2]/z[:, None].clamp_min(.15)
        focal = self.tensor([cam.fx, cam.fy])
        uv = focal*ray + self.tensor([cam.cx, cam.cy])
        tx, ty = normalize(focal*(t[:, :2]-ray*t[:, 2:]), dim=1).T
        # Double-angle moments avoid cancellation of antipodal tangents.
        moments = torch.stack((tx*tx-ty*ty, 2*tx*ty), 1)
        margin = (.018*z).clamp_min(self.margin)
        dst = torch.zeros((h*w, 2), device=self.device)
        # Integrate the center's visibility over its four bilinear neighbors.
        # Each receiver must also be on the same depth sheet. Taper the
        # Gaussian to zero at the stencil boundary so half-pixel shifts are continuous.
        xy = uv.round().long()[:, None] + self.offset
        a, b = xy.unbind(-1)
        index = (b*w+a).clamp(0, w*h-1)
        ok = (z[:, None] > .15) & (a >= 0) & (a < w) & (b >= 0) & (b < h)
        dz = (zbuf.flatten()[index]-z[:, None]).abs()/margin[:, None]
        visibility = torch.where(ok & (dz < 1.), (4.*(1.-dz)).clamp_max(1.), 0.)
        delta = xy-uv[:, None]
        center = ((1.-delta.abs()).clamp_min(0.).prod(-1)*visibility).sum(1)
        sigma = .9
        tail = float(np.exp(-.5*(2.5/sigma)**2))
        kernel = (torch.exp(-.5/sigma**2*delta.square().sum(-1))-tail).clamp_min(0.)/(1.-tail)
        weight = kernel * visibility * (self.weight*center)[:, None]
        dst.index_add_(0, index.flatten(), (moments[:, None]*weight[..., None]).reshape(-1, 2))
        strength = 1.-torch.exp(-1.25*torch.linalg.vector_norm(dst, dim=1))
        angle = .5*torch.atan2(dst[:, 1], dst[:, 0])
        out = torch.stack((strength, angle.cos(), angle.sin()), 0).view(3, h, w).cpu().numpy()
        result = out[0], out[1:].transpose(1, 2, 0)
        if not return_channels:
            return result
        # Reuse the exact visibility, weights and receiver indices of the axis pass.
        # Divide by accumulated mass so coincident samples cannot saturate weak cues.
        scores = torch.cat((self.scores, torch.ones_like(self.weight[:, None])), dim=1)
        accum = dst.new_zeros((h*w, scores.shape[1]))
        accum.index_add_(0, index.flatten(), (scores[:, None]*weight[..., None]).flatten(0, 1))
        channels = (accum[:, :-1] / accum[:, -1:].clamp_min(1e-7)).clamp_(0., 1.)
        maps = channels.T.reshape(-1, h, w).contiguous().cpu().numpy()
        return (*result, dict(zip(self.names, maps)))


def project_detail_surfels(field, cam, geom_buf, device="cpu"):
    return DetailSurfelProjector(field, device).project(cam, geom_buf)
