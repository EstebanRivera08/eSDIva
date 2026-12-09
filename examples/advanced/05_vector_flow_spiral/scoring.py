"""
How an estimate is checked: the phantom is known, so every velocity map is scored
against the true Poiseuille flow.

A voxel is trusted when its blood echo is strong and its projections agree. Trusted
voxels are pooled into small blocks; a block shows an arrow when its trust is high
enough. Four numbers sum up a map: random and systematic error in the vessel core,
precision (shown arrows on real flow) and recall (vessel blocks shown).
"""

import numpy as np
from scipy.ndimage import map_coordinates

from step1_probe_and_phantom import (
    FLOW_DIRECTION,
    PEAK_VELOCITY,
    VESSEL_CENTER_MM,
    VESSEL_LENGTH_MM,
    VESSEL_RADIUS_MM,
    along_and_across,
    true_velocity,
    unit,
    vessel_frame,
)

POOL_MM = 1.0  # arrows of the 2-D cuts: one per 1 x 1 mm block
SCORE_POOL_MM = 2.0  # blocks scored for precision and recall, and the 3-D arrows


# %% Trust, and pooling voxels into blocks.
def trust(flow_power, residual):
    """How far to believe a voxel: strong blood echo (power after the clutter filter)
    whose projections agree (small residual, m/s; floor at 5 % of the peak)."""
    return flow_power / (residual**2 + (0.05 * PEAK_VELOCITY) ** 2)


def block_size(voxels, block_mm=SCORE_POOL_MM):
    """Voxels per block along x, y, z for `block_mm` blocks."""
    step = [
        voxels[1, 0, 0, 0] - voxels[0, 0, 0, 0],
        voxels[0, 1, 0, 1] - voxels[0, 0, 0, 1],
        voxels[0, 0, 1, 2] - voxels[0, 0, 0, 2],
    ]
    return tuple(int(round(block_mm / s)) for s in step)


def pool(values, weight, block):
    """Weighted mean of `values` (..., k) over blocks of `block` samples per axis, and
    each block's summed weight. Samples past the last whole block are dropped."""
    shape = [n // b * b for n, b in zip(weight.shape, block)]
    crop = tuple(slice(0, n) for n in shape)
    split = [d for n, b in zip(shape, block) for d in (n // b, b)]
    w = np.nan_to_num(weight[crop]).reshape(split)
    v = np.nan_to_num(values[crop]).reshape(*split, values.shape[-1])
    inner = tuple(range(1, 2 * len(block), 2))
    total = w.sum(axis=inner)
    mean = (v * w[..., None]).sum(axis=inner) / np.maximum(total, 1e-30)[..., None]
    return mean, total


def kept_blocks(points, velocity, weight, block, keep=0.05):
    """Block centres, trust-pooled vectors, and which blocks are shown: those whose
    trust reaches `keep` of the best block."""
    pooled, total = pool(velocity, weight, block)
    centres, _ = pool(points, np.ones(weight.shape), block)
    return centres, pooled, total >= keep * total.max()


# %% The score.
def score(velocity, flow_power, residual, voxels):
    """Errors in % of the 0.5 m/s peak over the vessel core (true speed > half peak),
    each the mean over the three thirds of the tube:

    - random: spread of the lateral components around their own mean;
    - systematic: length of the mean error vector (what averaging cannot remove);
    - precision: shown 2 mm arrows that sit on real flow;
    - recall: vessel blocks that show an arrow.

    The other keys (per component, per third, direction error) feed step 5's details.
    """
    core = np.linalg.norm(true_velocity(voxels), axis=-1) > 0.5 * PEAK_VELOCITY
    third = np.digitize(
        along_and_across(voxels)[0], np.array([-1, 1]) * VESSEL_LENGTH_MM / 6
    )
    error = 100 * (velocity - true_velocity(voxels)) / PEAK_VELOCITY
    cosine = np.sum(unit(velocity) * FLOW_DIRECTION, axis=-1)
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))  # direction error
    parts = [error[core & (third == k)] for k in range(3)]
    block = block_size(voxels)
    centres, _, kept = kept_blocks(voxels, velocity, trust(flow_power, residual), block)
    inside = np.linalg.norm(true_velocity(centres), axis=-1) > 0
    return {
        "random": np.mean([p[:, :2].std(axis=0).mean() for p in parts]),
        "systematic": np.mean([np.linalg.norm(p.mean(axis=0)) for p in parts]),
        "precision": 100 * inside[kept].mean(),
        "recall": 100 * kept[inside].mean(),
        "random xyz": np.mean([p.std(axis=0) for p in parts], axis=0),
        "bias xyz": np.mean([p.mean(axis=0) for p in parts], axis=0),
        "random thirds": [p[:, :2].std(axis=0).mean() for p in parts],
        "systematic thirds": [np.linalg.norm(p.mean(axis=0)) for p in parts],
        "direction": [np.nanmean(angle[core]), np.nanstd(angle[core])],
    }


# %% Cuts through the vessel.
def sample(volume, axes, points):
    """Linear interpolation of a voxel volume (Nx, Ny, Nz[, k]) at points (mm)."""
    grid = [np.asarray(a) for a in axes.values()]
    index = [(points[..., k] - g[0]) / (g[1] - g[0]) for k, g in enumerate(grid)]
    if volume.ndim == 3:
        return map_coordinates(volume, index, order=1, cval=np.nan)
    return np.stack(
        [sample(volume[..., k], axes, points) for k in range(volume.shape[-1])], -1
    )


def vessel_cut(step):
    """The plane holding the vessel axis and the depth direction: along (s), across (t)
    and the points (S, T, 3)."""
    u, _, w = vessel_frame()
    s = np.arange(-VESSEL_LENGTH_MM / 2 - 6, VESSEL_LENGTH_MM / 2 + 6, step)
    t = np.arange(-VESSEL_RADIUS_MM - 6, VESSEL_RADIUS_MM + 6, step)
    return s, t, VESSEL_CENTER_MM + s[:, None, None] * u + t[None, :, None] * w
