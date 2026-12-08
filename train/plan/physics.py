from typing import Dict, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None


GRID_SPACING_M = 3000.0
EPS = 1e-6


def box_blur_2d(arr: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply edge-padded 2D box average filter using pure NumPy in float64 precision."""
    if kernel_size <= 1:
        return arr.astype(np.float32, copy=True)
    pad = kernel_size // 2
    padded = np.pad(arr.astype(np.float64), ((pad, pad), (pad, pad)), mode="edge")
    # Integral image in float64 avoids cumulative catastrophic cancellation on large DEM^2
    csum = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    csum = np.cumsum(np.cumsum(csum, axis=0), axis=1)
    h, w = arr.shape
    k = kernel_size
    total = (
        csum[k : k + h, k : k + w]
        - csum[:h, k : k + w]
        - csum[k : k + h, :w]
        + csum[:h, :w]
    )
    return (total / float(k * k)).astype(np.float32)


def local_std_2d(arr: np.ndarray, kernel_size: int) -> np.ndarray:
    """Compute local standard deviation in a square window using pure NumPy."""
    mean = box_blur_2d(arr, kernel_size)
    mean_sq = box_blur_2d(arr * arr, kernel_size)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    return np.sqrt(var + EPS).astype(np.float32)


def directional_sheltering(dem: np.ndarray, radii: Tuple[int, ...] = (1, 2, 4, 8)) -> np.ndarray:
    """
    Compute Winstral-style upwind topographic sheltering index (8 directions).

    WRF grid convention: row 0 = south, col 0 = west.
    Directions follow (d_row, d_col) for N, NE, E, SE, S, SW, W, NW.
    Positive value indicates higher terrain in that direction (sheltered).
    """
    directions = [
        (1, 0),    # N
        (1, 1),    # NE
        (0, 1),    # E
        (-1, 1),   # SE
        (-1, 0),   # S
        (-1, -1),  # SW
        (0, -1),   # W
        (1, -1),   # NW
    ]
    h, w = dem.shape
    dem_f = dem.astype(np.float32)
    rows = np.arange(h)[:, None]
    cols = np.arange(w)[None, :]
    maps = []
    for dr, dc in directions:
        step_dist = GRID_SPACING_M * np.hypot(dr, dc)
        max_slope = np.full((h, w), -1e9, dtype=np.float32)
        for rad in radii:
            rr = np.clip(rows + dr * rad, 0, h - 1)
            cc = np.clip(cols + dc * rad, 0, w - 1)
            slope_angle = (dem_f[rr, cc] - dem_f) / (rad * step_dist)
            max_slope = np.maximum(max_slope, slope_angle)
        maps.append(np.arctan(max_slope).astype(np.float32))
    return np.stack(maps, axis=0)  # (8, 70, 35)


def compute_static_topography(
    dem: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Build normalized static topographic tensor (21, 70, 35) and raw physical arrays.

    Grid orientation of dem/WRF: row 0 = south (+row = north = +V), col 0 = west (+col = east = +U).
    """
    dem_f = dem.astype(np.float32)
    dem_smooth_9 = box_blur_2d(dem_f, 9)
    delta_z_9 = dem_f - dem_smooth_9
    delta_z_3 = dem_f - box_blur_2d(dem_f, 3)
    delta_z_15 = dem_f - box_blur_2d(dem_f, 15)

    # Physical gradients in meters per meter (rise / run)
    dz_dy = np.gradient(dem_f, axis=0).astype(np.float32) / GRID_SPACING_M
    dz_dx = np.gradient(dem_f, axis=1).astype(np.float32) / GRID_SPACING_M
    slope = np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + EPS).astype(np.float32)
    cos_aspect = (dz_dx / (slope + EPS)).astype(np.float32)
    sin_aspect = (dz_dy / (slope + EPS)).astype(np.float32)

    d2z_dy2 = np.gradient(dz_dy, axis=0).astype(np.float32)
    d2z_dx2 = np.gradient(dz_dx, axis=1).astype(np.float32)
    laplacian = (d2z_dy2 + d2z_dx2).astype(np.float32)
    roughness_5 = local_std_2d(dem_f, 5)

    lat_grid, lon_grid = np.meshgrid(
        wrf_lats.astype(np.float32),
        wrf_lons.astype(np.float32),
        indexing="ij",
    )
    sheltering_8 = directional_sheltering(dem_f)  # (8, 70, 35)

    base_stack = np.stack(
        [
            dem_f,
            delta_z_9,
            delta_z_3,
            delta_z_15,
            dz_dx,
            dz_dy,
            slope,
            cos_aspect,
            sin_aspect,
            laplacian,
            roughness_5,
            lat_grid,
            lon_grid,
        ],
        axis=0,
    )  # (13, 70, 35)

    raw_static = np.concatenate([base_stack, sheltering_8], axis=0)  # (21, 70, 35)
    means = raw_static.mean(axis=(1, 2), keepdims=True)
    stds = np.maximum(raw_static.std(axis=(1, 2), keepdims=True), 1e-6)
    norm_static = ((raw_static - means) / stds).astype(np.float32)

    return {
        "static_norm": norm_static,
        "delta_z_km": (delta_z_9 / 1000.0).astype(np.float32),
        "dz_dx": dz_dx,
        "dz_dy": dz_dy,
        "sheltering_8": sheltering_8,
    }


def compute_grid_sample_coords(
    gfs_lats: np.ndarray,
    gfs_lons: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
) -> np.ndarray:
    """
    Build normalized [-1, 1] sampling grid of shape (70, 35, 2) for F.grid_sample.

    GFS row 0 = north (descending lat), WRF row 0 = south (ascending lat).
    """
    lat_grid, lon_grid = np.meshgrid(wrf_lats, wrf_lons, indexing="ij")
    gy = (lat_grid - gfs_lats[0]) / (gfs_lats[-1] - gfs_lats[0]) * 2.0 - 1.0
    gx = (lon_grid - gfs_lons[0]) / (gfs_lons[-1] - gfs_lons[0]) * 2.0 - 1.0
    return np.stack([gx, gy], axis=-1).astype(np.float32)


def interpolate_gfs_to_wrf_numpy(
    x_gfs: np.ndarray,
    gfs_lats: np.ndarray,
    gfs_lons: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
) -> np.ndarray:
    """
    Exact bilinear interpolation of GFS (N, 17, 13, C) to WRF (N, 70, 35, C) in NumPy.

    Matches F.grid_sample(..., mode='bilinear', align_corners=True).
    """
    # Flip GFS latitude axis from north->south to south->north (ascending)
    lat_asc = gfs_lats[::-1].astype(np.float64)
    lon_asc = gfs_lons.astype(np.float64)
    x_south_up = x_gfs[:, ::-1, :, :]

    fi = np.interp(wrf_lats.astype(np.float64), lat_asc, np.arange(len(lat_asc)))
    fj = np.interp(wrf_lons.astype(np.float64), lon_asc, np.arange(len(lon_asc)))

    i0 = np.clip(np.floor(fi).astype(np.int64), 0, len(lat_asc) - 2)
    j0 = np.clip(np.floor(fj).astype(np.int64), 0, len(lon_asc) - 2)
    di = (fi - i0).astype(np.float32)[None, :, None, None]
    dj = (fj - j0).astype(np.float32)[None, None, :, None]

    c00 = x_south_up[:, i0][:, :, j0]
    c01 = x_south_up[:, i0][:, :, j0 + 1]
    c10 = x_south_up[:, i0 + 1][:, :, j0]
    c11 = x_south_up[:, i0 + 1][:, :, j0 + 1]

    out = (c00 * (1.0 - dj) + c01 * dj) * (1.0 - di) + (c10 * (1.0 - dj) + c11 * dj) * di
    return out.astype(np.float32)


def compute_physical_anchor(
    x_gfs: np.ndarray,
    delta_z_km: np.ndarray,
    gfs_lats: np.ndarray,
    gfs_lons: np.ndarray,
    wrf_lats: np.ndarray,
    wrf_lons: np.ndarray,
    lapse_rate_k_per_km: float = 3.45,
) -> np.ndarray:
    """
    Compute drift-resistant physical baseline on WRF grid (N, 70, 35, 4).

    Anchors temperature to GFS interpolated minus adiabatic elevation adjustment,
    and anchors RH, U, V to bilinearly interpolated GFS fields.
    """
    interp = interpolate_gfs_to_wrf_numpy(x_gfs, gfs_lats, gfs_lons, wrf_lats, wrf_lons)
    anchor = interp.copy()
    anchor[..., 0] = np.clip(anchor[..., 0], 0.0, 100.0)
    anchor[..., 1] = anchor[..., 1] - float(lapse_rate_k_per_km) * delta_z_km[None, :, :]
    return anchor.astype(np.float32)


def dewpoint_magnus_numpy(t_kelvin: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Compute dew point temperature in Kelvin using Magnus-Tetens formula."""
    t_c = t_kelvin - 273.15
    rh = np.clip(rh_pct, 1.0, 100.0)
    alpha = np.log(rh / 100.0) + (17.625 * t_c) / (243.04 + t_c + EPS)
    td_c = (243.04 * alpha) / (17.625 - alpha + EPS)
    return (td_c + 273.15).astype(np.float32)


def dewpoint_magnus_torch(t_kelvin, rh_pct):
    """Differentiable Magnus-Tetens dew point in Kelvin for physics-informed loss."""
    t_c = t_kelvin - 273.15
    rh = torch.clamp(rh_pct, 1.0, 100.0)
    alpha = torch.log(rh / 100.0) + (17.625 * t_c) / (243.04 + t_c + 1e-5)
    td_c = (243.04 * alpha) / (17.625 - alpha + 1e-5)
    return td_c + 273.15


def saturation_vapor_pressure_hpa(t_kelvin: np.ndarray) -> np.ndarray:
    """Saturation vapor pressure in hPa via Magnus equation."""
    t_c = np.clip(t_kelvin - 273.15, -60.0, 60.0)
    return (6.1094 * np.exp((17.625 * t_c) / (t_c + 243.04))).astype(np.float32)


def compute_gfs_derived_features(
    x_gfs: np.ndarray,
    idx_m1: np.ndarray,
    idx_p1: np.ndarray,
    idx_m3: np.ndarray,
    idx_p3: np.ndarray,
) -> np.ndarray:
    """
    Build coarse-grid physical and synoptic features on GFS (N, 17, 13, 25).

    GFS convention: row 0 = north (+row = south = -y), col 0 = west (+col = east = +x).
    """
    rh = x_gfs[..., 0]
    temp = x_gfs[..., 1]
    u = x_gfs[..., 2]
    v = x_gfs[..., 3]

    td = dewpoint_magnus_numpy(temp, rh)
    es = saturation_vapor_pressure_hpa(temp)
    vpd = es * (1.0 - np.clip(rh, 0.0, 100.0) / 100.0)
    ws = np.sqrt(u * u + v * v + EPS)

    # Spatial derivatives on GFS grid (negate row axis for northward +y)
    du_dx = np.gradient(u, axis=2)
    du_dy = -np.gradient(u, axis=1)
    dv_dx = np.gradient(v, axis=2)
    dv_dy = -np.gradient(v, axis=1)
    div = du_dx + dv_dy
    vort = dv_dx - du_dy

    dt_dx = np.gradient(temp, axis=2)
    dt_dy = -np.gradient(temp, axis=1)
    drh_dx = np.gradient(rh, axis=2)
    drh_dy = -np.gradient(rh, axis=1)

    # Temporal tendencies (centered 2h and 6h)
    tend_2h = 0.5 * (x_gfs[idx_p1] - x_gfs[idx_m1])  # (N, 17, 13, 4)
    tend_6h = (x_gfs[idx_p3] - x_gfs[idx_m3]) / 6.0  # (N, 17, 13, 4)

    # Synoptic domain means and coast-to-Amazon / north-south contrasts
    dom_mean = x_gfs.mean(axis=(1, 2), keepdims=True)  # (N, 1, 1, 4)
    dom_mean_grid = np.broadcast_to(dom_mean, x_gfs.shape)

    t_we = (temp[:, :, -3:].mean(axis=(1, 2), keepdims=True) - temp[:, :, :3].mean(axis=(1, 2), keepdims=True))
    rh_we = (rh[:, :, -3:].mean(axis=(1, 2), keepdims=True) - rh[:, :, :3].mean(axis=(1, 2), keepdims=True))
    t_ns = (temp[:, :3, :].mean(axis=(1, 2), keepdims=True) - temp[:, -3:, :].mean(axis=(1, 2), keepdims=True))
    rh_ns = (rh[:, :3, :].mean(axis=(1, 2), keepdims=True) - rh[:, -3:, :].mean(axis=(1, 2), keepdims=True))

    syn_contrasts = np.concatenate(
        [
            np.broadcast_to(t_we, temp.shape)[..., None],
            np.broadcast_to(rh_we, rh.shape)[..., None],
            np.broadcast_to(t_ns, temp.shape)[..., None],
            np.broadcast_to(rh_ns, rh.shape)[..., None],
        ],
        axis=-1,
    )  # (N, 17, 13, 4)

    scalar_derived = np.stack(
        [td, vpd, ws, div, vort, dt_dx, dt_dy, drh_dx, drh_dy],
        axis=-1,
    )  # (N, 17, 13, 9)

    out = np.concatenate(
        [scalar_derived, tend_2h, tend_6h, dom_mean_grid, syn_contrasts],
        axis=-1,
    )  # (N, 17, 13, 25)
    return out.astype(np.float32)


def compute_highres_interactions_torch(
    gfs_interp,
    hours_float,
    delta_z_km,
    dz_dx,
    dz_dy,
    sheltering_8,
    lapse_rate_k_per_km: float = 3.45,
):
    """
    Compute dynamic GFS x Topography x Solar interaction channels on (B, 13, 70, 35).

    Args:
        gfs_interp: physical (unnormalized) interpolated GFS at time t, shape (B, 4, 70, 35)
        hours_float: UTC hours, shape (B,)
        delta_z_km, dz_dx, dz_dy: buffers of shape (1, 1, 70, 35)
        sheltering_8: buffer of shape (1, 8, 70, 35)
    """
    orig_dtype = gfs_interp.dtype
    device_type = gfs_interp.device.type if gfs_interp.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        gfs_f = gfs_interp.float()
        h_f = hours_float.float()
        rh = gfs_f[:, 0:1]
        temp = gfs_f[:, 1:2]
        u = gfs_f[:, 2:3]
        v = gfs_f[:, 3:4]

        t_adiabatic = temp - float(lapse_rate_k_per_km) * delta_z_km.float()
        upslope = u * dz_dx.float() + v * dz_dy.float()
        cross_slope = -u * dz_dy.float() + v * dz_dx.float()
        wind_speed = torch.sqrt(u * u + v * v + 1e-4)

        # Solar angle approximation for Peru (~UTC-5, solar noon around 17 UTC)
        phi = (2.0 * np.pi / 24.0) * (h_f - 17.0)
        sin_phi = torch.sin(phi)[:, None, None, None]
        cos_phi = torch.cos(phi)[:, None, None, None]
        solar_elev = torch.clamp(cos_phi, min=0.0)
        solar_ew = sin_phi * dz_dx.float()
        solar_forcing = solar_elev * (1.0 - 0.5 * torch.clamp(rh, 0.0, 100.0) / 100.0)

        # Project 8-direction sheltering onto instantaneous upwind and downwind vectors
        # Sheltering order: N(0,1), NE(0.707,0.707), E(1,0), SE(0.707,-0.707), S(0,-1), ...
        # Wind blows toward (u, v), so upwind direction is (-u, -v).
        inv_sqrt2 = 0.70710678
        dir_x = torch.tensor(
            [0.0, inv_sqrt2, 1.0, inv_sqrt2, 0.0, -inv_sqrt2, -1.0, -inv_sqrt2],
            device=gfs_f.device,
            dtype=torch.float32,
        )[None, :, None, None]
        dir_y = torch.tensor(
            [1.0, inv_sqrt2, 0.0, -inv_sqrt2, -1.0, -inv_sqrt2, 0.0, inv_sqrt2],
            device=gfs_f.device,
            dtype=torch.float32,
        )[None, :, None, None]

        u_hat = u / (wind_speed + 1e-4)
        v_hat = v / (wind_speed + 1e-4)
        upwind_align = torch.clamp((-u_hat) * dir_x + (-v_hat) * dir_y, min=0.0)
        downwind_align = torch.clamp(u_hat * dir_x + v_hat * dir_y, min=0.0)

        upwind_w = upwind_align / (upwind_align.sum(dim=1, keepdim=True) + 1e-5)
        downwind_w = downwind_align / (downwind_align.sum(dim=1, keepdim=True) + 1e-5)
        sh_f = sheltering_8.float()
        upwind_shelter = (upwind_w * sh_f).sum(dim=1, keepdim=True)
        downwind_block = (downwind_w * sh_f).sum(dim=1, keepdim=True)

        # Scale channels to O(1) for clean neural network fusion
        out = torch.cat(
            [
                (rh - 75.0) / 20.0,
                (temp - 285.0) / 8.0,
                u / 4.0,
                v / 4.0,
                (t_adiabatic - 285.0) / 8.0,
                upslope * 5.0,
                cross_slope * 5.0,
                wind_speed / 4.0,
                solar_elev.expand_as(rh),
                solar_ew * 10.0,
                solar_forcing,
                upwind_shelter * 3.0,
                downwind_block * 3.0,
            ],
            dim=1,
        )
    return out.to(orig_dtype)
