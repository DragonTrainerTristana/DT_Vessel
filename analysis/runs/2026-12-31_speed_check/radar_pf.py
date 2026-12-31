"""Scratch prototype (2026-12-28): radar with ships beyond reach filtered out first.

A target ship farther than RADAR_RANGE + hull half-diagonal + 1 m cannot give any ray a hit inside the
radar range, so leaving it out cannot change best = min(...). The kept pairs use the same element-wise
formula (_obb_cand) as the original, and min is exact, so the output should be bit-identical.
"""
import math

import torch


def install(vg):
    reach = vg.RADAR_RANGE + math.hypot(vg.SHIP_HALF_LEN, vg.SHIP_HALF_BEAM) + 1.0

    def _radar_pf(self, pos=None, heading=None):
        pos = self.pos if pos is None else pos
        heading = self.heading if heading is None else heading
        E, N, R = pos.shape[0], self.N, vg.RADAR_RAYS
        h_rad = heading * vg.DEG
        cos_h, sin_h = torch.cos(h_rad), torch.sin(h_rad)
        lx = self.ray_local[:, 0]
        lz = self.ray_local[:, 1]
        wx = lx[None, None] * cos_h[..., None] + lz[None, None] * sin_h[..., None]
        wz = -lx[None, None] * sin_h[..., None] + lz[None, None] * cos_h[..., None]
        origin = pos
        best = torch.full((E, N, R), vg.RADAR_RANGE, device=self.device, dtype=self.dtype)
        chunk = max(1, self._RADAR_CHUNK_BYTES // (E * N * R * 4))
        K = self.obstacles.shape[0]
        for k0 in range(0, K, chunk):
            best = torch.minimum(best, self._ray_circles_min(origin, wx, wz, self.obstacles[k0:k0 + chunk],
                                                             self.obstacle_r))
        # (b) other ships: only (caster, target) pairs within reach
        ddx = pos[:, :, None, 0] - pos[:, None, :, 0]
        ddz = pos[:, :, None, 1] - pos[:, None, :, 1]
        near = (ddx * ddx + ddz * ddz) <= reach * reach
        near &= ~torch.eye(N, dtype=torch.bool, device=self.device)[None]
        e, i, j = near.nonzero(as_tuple=True)                       # one host sync
        if e.numel():
            cand = self._obb_cand(origin[e, i], wx[e, i], wz[e, i], pos[e, j],
                                  cos_h[e, j][:, None], sin_h[e, j][:, None],
                                  torch.zeros(e.shape[0], 1, dtype=torch.bool, device=self.device))   # [P,R]
            flat = best.view(E * N, R)
            flat.scatter_reduce_(0, (e * N + i)[:, None].expand(-1, R), cand, reduce='amin', include_self=True)
        best = self._ray_walls(origin, wx, wz, best)
        return best / vg.RADAR_RANGE - 0.5

    vg.VesselBatchEnv._radar_orig = vg.VesselBatchEnv._radar
    vg.VesselBatchEnv._radar = _radar_pf
