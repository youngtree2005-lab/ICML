"""Small static RGB-D point and isotropic Gaussian archives for the paired readout pilot."""
import hashlib
import numpy as np


VIEWS = ("agentview", "robot0_eye_in_hand")
PIXELS = 128
POINT = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("alpha", "u1")])
GAUSSIAN = np.dtype(POINT.descr + [("sigma", "<f4")])
assert (POINT.itemsize, GAUSSIAN.itemsize) == (16, 20)


def conditions():
    result = {}
    for scale in (256, 512, 1024):
        for representation, dtype in (("points", POINT), ("gaussian", GAUSSIAN)):
            for matching, count in (("count", scale), ("bytes", scale * 20 // dtype.itemsize)):
                result.setdefault((representation, count), []).append({"match": matching, "scale": scale})
    return result


def calibration(sim):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
    return {v: (get_camera_intrinsic_matrix(sim, v, PIXELS, PIXELS), get_camera_extrinsic_matrix(sim, v)) for v in VIEWS}


def sample_frame(sim, obs, tick, count):
    from robosuite import macros
    from robosuite.utils.camera_utils import get_real_depth_map
    assert macros.IMAGE_CONVENTION == "opengl"
    # Positions in a fixed interleaving of the three registered prefix observation times.
    slots = np.arange(tick, count, 3)
    indices = np.random.default_rng(34884 + tick).permutation(2 * PIXELS**2)[:len(slots)]
    cam_id, flat = np.divmod(indices, PIXELS**2)
    y, x = np.divmod(flat, PIXELS)
    xyz = np.empty((len(slots), 3))
    rgb = np.empty((len(slots), 3), dtype="u1")
    sigma = np.empty(len(slots))
    max_error = 0.
    for ci, (name, (k, pose)) in enumerate(calibration(sim).items()):
        use = cam_id == ci
        xx, yy = x[use], y[use]
        depth = get_real_depth_map(sim, obs[name + "_depth"][::-1, :, 0])[yy, xx]
        assert np.isfinite(depth).all() and depth.min() > 0
        rays = np.column_stack((xx, yy, np.ones(len(xx)))) @ np.linalg.inv(k).T
        camera = rays * depth[:, None]
        xyz[use] = camera @ pose[:3,:3].T + pose[:3,3]
        rgb[use] = obs[name + "_image"][::-1][yy, xx]
        sigma[use] = 1.5 * depth / k[0,0]
        check = (xyz[use] - pose[:3,3]) @ pose[:3,:3] @ k.T
        max_error = max(max_error, float(np.max(np.abs(check[:,:2] / check[:,2:] - np.column_stack((xx, yy))))))
    assert max_error < 1e-3
    return slots, xyz, rgb, sigma, max_error


def new_banks():
    return {key: np.zeros(key[1], dtype=POINT if key[0] == "points" else GAUSSIAN) for key in conditions()}


def write_frame(banks, sim, obs, tick):
    slots, xyz, rgb, sigma, error = sample_frame(sim, obs, tick, max(count for _, count in banks))
    for (kind, count), bank in banks.items():
        take = slots < count
        dest = slots[take]
        bank["xyz"][dest] = xyz[take]
        bank["rgb"][dest] = rgb[take]
        bank["alpha"][dest] = 255 if kind == "points" else 242
        if kind == "gaussian":
            bank["sigma"][dest] = sigma[take]
    return error


def render(bank, k, pose):
    camera = (bank["xyz"].astype("f8") - pose[:3,3]) @ pose[:3,:3]
    visible = np.flatnonzero(camera[:,2] > .005)
    proj = camera[visible] @ k.T
    uv = proj[:,:2] / proj[:,2:]
    z = camera[visible,2]
    h = PIXELS
    canvas = np.zeros((h*h,3), dtype="f8")
    if bank.dtype == POINT:
        pix = np.rint(uv).astype(int)
        valid = np.all((pix >= 0) & (pix < h), axis=1)
        loc = pix[valid,1] * h + pix[valid,0]
        order = np.lexsort((visible[valid], z[valid], loc))
        occupied, first = np.unique(loc[order], return_index=True)
        canvas[occupied] = bank["rgb"][visible[valid][order[first]]]
    else:
        sigma = np.maximum(.3, bank["sigma"][visible] * k[0,0] / z)
        radius = 5
        grid = np.mgrid[-radius:radius+1,-radius:radius+1].reshape(2,-1).T
        coords = np.rint(uv).astype(int)[:,None,:] + grid[None,:,:]
        dist2 = np.sum((coords - uv[:,None,:])**2, axis=2)
        ok = np.all((coords >= 0) & (coords < h), axis=2) & (dist2 <= (3*sigma[:,None])**2)
        obj, offset = np.where(ok)
        px = coords[obj,offset]
        loc = px[:,1]*h + px[:,0]
        order = np.lexsort((visible[obj],z[obj],loc))
        loc, obj, offset = loc[order], obj[order], offset[order]
        alpha = bank["alpha"][visible[obj]]/255 * np.exp(-.5*dist2[obj,offset]/sigma[obj]**2)
        occupied, first, inverse = np.unique(loc, return_index=True, return_inverse=True)
        prefix = np.r_[0.,np.cumsum(np.log1p(-alpha))]
        weights = alpha*np.exp(prefix[:-1] - prefix[first[inverse]])
        color = bank["rgb"][visible[obj]]
        for channel in range(3):
            canvas[:,channel] = np.bincount(loc, weights=weights*color[:,channel], minlength=h*h)
    # The frozen LIBERO policy receives its original OpenGL row convention.
    return np.rint(np.clip(canvas,0,255)).astype("u1").reshape(h,h,3)[::-1].copy(), len(occupied)/(h*h)


def bank_hash(bank):
    return hashlib.sha256(bank.tobytes()).hexdigest()
