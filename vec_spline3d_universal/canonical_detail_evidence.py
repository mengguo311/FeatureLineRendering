"""Certify finite curve intervals using calibrated RGB edges and depth contact."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


_EDGE_DISTANCE_PX = 2.0
_NORMALIZED_DEPTH_ERROR = 2.15
_TANGENT_COS = math.cos(math.radians(32.0))
_PAIR_COS = math.cos(math.radians(5.0))
_WIDE_PAIR_COS = math.cos(math.radians(10.0))
_NEIGHBOR = [(x, y) for y in range(-2, 3) for x in range(-2, 3)]


@dataclass(frozen=True)
class DetailEvidence:
    supported: np.ndarray
    supporting_views: np.ndarray
    independent_views: np.ndarray
    support_mask: np.ndarray
    observable_views: np.ndarray
    observable_mask: np.ndarray
    match_pixel: np.ndarray
    reprojection_distance_px: np.ndarray


class CanonicalDetailEvidence:
    """Check the same optical cell and original camera depth in each view.

    Only training-view edge fields and depth buffers are used. A per-view
    witness is a measured RGB skeleton cell whose depth lift lies near the
    sampled 3D curve and whose projected tangent agrees. The returned
    support mask retains these individual view witnesses for interval tests.
    """

    def __init__(self, evaluator: GPUViewFieldEvaluator, *, pixel_scale: float) -> None:
        if any(view.split != "train" for view in evaluator.views):
            raise ValueError("Detail evidence expects training views.")
        if not np.isfinite(pixel_scale) or pixel_scale <= 0.:
            raise ValueError("Pixel scale must be positive and finite.")
        self.evaluator = evaluator
        self.pixel_scale = float(pixel_scale)
        self.offsets = torch.tensor(_NEIGHBOR, device=evaluator.device, dtype=torch.int64)
        edges = np.stack([view.skeleton if view.skeleton is not None else view.edge_mask
                          for view in evaluator.views])
        self.edges = torch.as_tensor(edges, dtype=torch.bool, device=evaluator.device).flatten(1)
        self.alpha = evaluator.maps[:, 0].reshape(evaluator.num_views, -1)
        self.depth = evaluator.maps[:, 4].reshape(evaluator.num_views, -1)
        self.jump = evaluator.maps[:, 5].reshape(evaluator.num_views, -1)
        self.tangents = evaluator.tang2d.reshape(evaluator.num_views, 2, -1)
        self.focal = torch.stack((evaluator.fx, evaluator.fy), dim=-1)[:, None, None, :]
        self.principal = torch.stack((evaluator.cx, evaluator.cy), dim=-1)[:, None, None, :]

    def _pixels(
        self, points: torch.Tensor, tangents: torch.Tensor, edge_distance_px: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ev = self.evaluator
        xyz = torch.einsum("vij,nj->vni", ev.R, points) + ev.t[:, None, :]
        z = xyz[..., 2].clamp_min(1.e-6)
        uv = xyz[..., :2] / z[..., None] * self.focal[:, 0] + self.principal[:, 0]
        inside = ((xyz[..., 2] > 1.e-6) & (uv[..., 0] >= 0.) & (uv[..., 0] <= ev.w-1)
                  & (uv[..., 1] >= 0.) & (uv[..., 1] <= ev.h-1))
        center = uv.clamp(min=0.).minimum(uv.new_tensor((ev.w-1, ev.h-1))).round().long()
        center_index = center[..., 1]*ev.w + center[..., 0]
        cells = center[:, :, None, :] + self.offsets
        fits_frame = ((cells >= 0) & (cells < cells.new_tensor((ev.w, ev.h)))).all(dim=-1)
        x = cells[..., 0].clamp(0, ev.w-1)
        y = cells[..., 1].clamp(0, ev.h-1)
        ix = (y*ev.w+x).flatten(1)

        def observe(values: torch.Tensor) -> torch.Tensor:
            return values.gather(1, ix).reshape_as(x)

        pitch = (z/(ev.fx*ev.fy).sqrt()[:, None]).clamp(
            min=.50*self.pixel_scale, max=2.*self.pixel_scale)
        center_depth = self.depth.gather(1, center_index)
        center_opaque = (self.alpha.gather(1, center_index) >= .85) & (center_depth > 0.)
        center_depth_error = z - center_depth
        visible = (~center_opaque) | (center_depth_error <= 3.0*pitch)
        not_open_space = (~center_opaque) | (center_depth_error >= -4.5*pitch) | (
            self.jump.gather(1, center_index) > .012)
        valid = inside & ev.has_depth[:, None] & visible

        t_camera = torch.einsum("vij,nj->vni", ev.R, tangents)
        projected = (t_camera[..., :2] - (xyz[..., :2]/z[..., None])*t_camera[..., 2:3])*self.focal[:, 0]
        projected_norm = projected.norm(dim=-1)
        tangent_2d = projected/projected_norm.clamp_min(1.e-6)[..., None]
        valid &= (projected_norm*self.pixel_scale/z >= .17)

        pixel_delta = cells.to(dtype=uv.dtype) - uv[:, :, None, :]
        distance_sq = pixel_delta.square().sum(dim=-1)
        local = distance_sq <= edge_distance_px**2
        line = observe(self.edges) & local & fits_frame
        tx, ty = (observe(channel) for channel in self.tangents.unbind(dim=1))
        match = (tx*tangent_2d[..., 0:1] + ty*tangent_2d[..., 1:2]).abs()
        agreement = match/(tx.square()+ty.square()).sqrt().clamp_min(.15)
        line &= agreement >= _TANGENT_COS

        depth = observe(self.depth)
        depth_recorded = torch.isfinite(depth) & (depth > 0.) & (observe(self.alpha) >= .58)
        observable = valid & (depth_recorded & local & fits_frame).any(dim=-1)
        z_error = depth-z[..., None]
        normalized_z_error = z_error/pitch[..., None]
        contact = depth_recorded & (normalized_z_error.abs() <= _NORMALIZED_DEPTH_ERROR)
        # The RGB witness and depth come from the same pixel, without lifting
        # a shifted RGB observation using the candidate's own depth.
        measured_xy = (cells - self.principal)/self.focal * depth[..., None]
        xy_error = measured_xy - xyz[..., None, :2]
        contact &= (xy_error.square().sum(dim=-1) + z_error.square()) <= (2.65*pitch[..., None])**2
        admissible = observable[..., None] & not_open_space[..., None] & line & contact
        # Choose only once from the observed pixels. Callers can reject a
        # claimed match, but cannot replace it with another nearby line.
        cost = distance_sq + .20*normalized_z_error.square() + .35*(1.-agreement.clamp(max=1.))
        best_cost, best = torch.min(cost.masked_fill(~admissible, torch.inf), dim=-1, keepdim=True)
        found = best_cost.squeeze(-1).isfinite()
        native_index = (y*ev.w+x).gather(-1, best).squeeze(-1).to(torch.int32)
        reprojection_distance = distance_sq.gather(-1, best).squeeze(-1).sqrt()
        return (found, observable, native_index.masked_fill(~found, -1),
                reprojection_distance.masked_fill(~found, torch.inf))

    def _angular_count(self, points: torch.Tensor, witnesses: torch.Tensor) -> torch.Tensor:
        count = witnesses.sum(dim=0).clamp(max=1).to(dtype=torch.uint8)
        needed = torch.nonzero(witnesses.sum(dim=0) >= 2, as_tuple=False).flatten()
        for chunk in needed.split(512):
            sight = self.evaluator.cams[None, :, :] - points[chunk, None, :]
            unit_sight = F.normalize(sight, dim=-1)
            dot = torch.bmm(unit_sight, unit_sight.transpose(1, 2))
            votes = witnesses[:, chunk].T & (sight.norm(dim=-1) > 1.e-6)
            observed = votes[:, :, None] & votes[:, None, :]
            pairs = observed & (dot <= _PAIR_COS)
            wide = observed & (dot <= _WIDE_PAIR_COS)
            count[chunk] += pairs.flatten(1).any(dim=1).to(dtype=torch.uint8)
            # A pair contributes to the three-view certificate only if one
            # additional camera has enough angular separation from both ends.
            connections = pairs.to(dtype=torch.float32)
            common = torch.bmm(connections, connections) > 0.
            count[chunk] += (common & wide).flatten(1).any(dim=1).to(dtype=torch.uint8)
        return count

    def _prepare_points(self, points_world: np.ndarray) -> torch.Tensor:
        points = torch.as_tensor(points_world, dtype=torch.float32, device=self.evaluator.device)
        if points.ndim != 2 or points.shape[1] != 3 or not torch.isfinite(points).all():
            raise ValueError("Expected finite world points with shape (N, 3).")
        return points

    @torch.no_grad()
    def independent_support(
        self, points_world: np.ndarray, support_mask: np.ndarray, *, minimum_views: int = 3,
    ) -> np.ndarray:
        """Validate a shared set of original view witnesses at given world points."""
        points = self._prepare_points(points_world)
        mask = torch.as_tensor(support_mask, dtype=torch.bool, device=points.device)
        if mask.shape != (self.evaluator.num_views, len(points)):
            raise ValueError("Support mask must have shape (training views, N).")
        if minimum_views not in (2, 3):
            raise ValueError("A certificate requires two or three separated training cameras.")
        return (self._angular_count(points, mask) >= minimum_views).cpu().numpy()

    @torch.no_grad()
    def lift_witness_pixels(self, match_pixel: np.ndarray) -> np.ndarray:
        """Lift matched RGB pixels with their own measured depth, in world coordinates."""
        ev = self.evaluator
        pixel = torch.as_tensor(match_pixel, dtype=torch.long, device=ev.device)
        index = pixel.clamp_min(0)
        depth = self.depth.gather(1, index)
        xy = torch.stack((index % ev.w, index // ev.w), dim=-1)
        xy = (xy - self.principal[:, 0])/self.focal[:, 0] * depth[..., None]
        camera = torch.cat((xy, depth[..., None]), dim=-1)
        world = torch.einsum("vij,vni->vnj", ev.R, camera - ev.t[:, None, :])
        return world.masked_fill((pixel < 0)[..., None], torch.nan).cpu().numpy()

    @torch.no_grad()
    def query(
        self, points_world: np.ndarray, tangents_world: np.ndarray, *, edge_distance_px: float = _EDGE_DISTANCE_PX,
    ) -> DetailEvidence:
        """Find RGB-D witnesses and their unique best native pixel in each view."""
        points = self._prepare_points(points_world)
        tangents = self._prepare_points(tangents_world)
        if tangents.shape != points.shape:
            raise ValueError("Each point requires a world tangent.")
        if not 0. < edge_distance_px <= _EDGE_DISTANCE_PX:
            raise ValueError("Edge distance must be in (0, 2] pixels.")
        tangents = F.normalize(tangents, dim=-1)
        views = torch.zeros((self.evaluator.num_views, len(points)), dtype=torch.bool, device=points.device)
        observable = torch.zeros_like(views)
        match_pixel = torch.empty(views.shape, dtype=torch.int32, device=points.device)
        reprojection_distance = torch.empty(views.shape, dtype=torch.float32, device=points.device)
        step = max(128, min(2048, 64_000//max(1, self.evaluator.num_views)))
        for start in range(0, len(points), step):
            stop = start + step
            region = slice(start, stop)
            matches = self._pixels(points[region], tangents[region], edge_distance_px)
            views[:, region], observable[:, region], match_pixel[:, region], reprojection_distance[:, region] = matches
        independent = self._angular_count(points, views).cpu().numpy()
        return DetailEvidence(independent == 3, views.sum(dim=0).cpu().numpy(), independent,
                              views.cpu().numpy(), observable.sum(dim=0).cpu().numpy(), observable.cpu().numpy(),
                              match_pixel.cpu().numpy(), reprojection_distance.cpu().numpy())
