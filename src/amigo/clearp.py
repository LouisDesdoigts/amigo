"""Differentiable JWST OTE + NIRISS CLEARP pupil models built from geometric primitives.

Provenance and coordinate conventions
-------------------------------------
1. **NIRISS CLEARP hardware (`ClearpPARMask`)**:
   In STPSF (`stpsf.optics.NIRISS_CLEARP`), ``CLEARP`` is not read from the legacy
   ``MASKCLEAR.fits.gz`` file (an unused pre-launch OTE mask); it is defined
   analytically from COMDEV engineering drawing ``196847 Rev 0`` (*Modified
   Calibration Optic Holder — NIRISS*, supplied by Loïc Albert) with internal
   pupil diameter ``39.0 mm`` mapped onto the JWST circumscribed primary diameter
   ``D = 6.603464 m`` (``BALL-JWST-SYST-05-003``), giving magnification
   ``M_p = 6.603464 / 39.0 = 0.1693195897 m/mm``:
   - Central circular Pupil Alignment Reference (PAR) obscuration of nominal
     radius ``R_PAR = 6.0 * M_p = 1.01591754 m`` (with optional ``par_offset``
     and azimuthal Fourier ``par_harmonics`` for flexible flight calibration);
   - Three support vanes of nominal width ``w_vane = 2.0 * M_p = 0.33863918 m``
     aligned at ``-90 deg`` (``-Y``), ``+30 deg``, and ``+150 deg`` CCW from
     ``+X`` in the OTE exit pupil (``dLux`` spider angles ``[0, 120, 240] deg``,
     with independent per-vane widths, angles, and lateral offsets);
   - Physical ``~3.8%`` oversized 30-sided tricontagon outer stop (avoiding the
     ``1.12%`` spurious B-segment clipping of STPSF's simplified ``39 mm``
     circular outer edge under flight pupil shear; ``outer_stop="circular"``
     retains STPSF's exact ``39 mm`` circle for regression comparisons).
   - Default ``pad_factor = 1.2`` (grid width ``diameter = 1.2 * 6.603464 =
     7.924157 m``, ``[-3.962 m, +3.962 m]``) so neither the sheared ``CLEARP``
     tricontagon/circle (reaching ``3.63 m`` at nominal shear) nor a shifted OTE
     primary is ever clipped at the edges of the array, while eliminating
     periodic Fourier OPD wrap-around across outer mirror segments.

2. **OTE exit-pupil frame alignment & ``camino`` WFS input (`prepare_camino_wfs_opd`)**:
   ``AMIOptics`` applies ``("InvertY", dl.Flip(0))`` immediately upstream of
   ``pupil_mask`` and propagates with ``dLux`` 0.15 ``MFTPropagator``
   (forward kernel ``exp(-2 pi i (x theta_x + y theta_y) / lambda)``). That places
   ``pupil_mask`` directly in STPSF's **OTE exit-pupil frame** (``+X = +V2``,
   ``+Y = -V3``: single OTE vertical strut along ``-Y``, upper diagonal struts at
   ``+60 deg`` and ``+120 deg``, nominal flight pupil shear
   ``(+0.0243 D, -0.0141 D) = (+0.160464, -0.093109) m``). Because ``camino``
   stores entrance-pupil OPDs with ``opd_phase_sign = -1`` and ``amigo`` applies
   ``wavefront.add_opd(-opd)``, transferring a ``Z1..Z4``-projected ``camino``
   map into ``amigo`` requires an exit-pupil Y-flip (``flipud``) with ``+1`` sign.
"""

from copy import copy
import equinox as eqx
import jax
import jax.numpy as np
from jax import Array, lax, vmap
from jax.scipy.ndimage import map_coordinates
import numpy as onp
import dLux as dl
import dLux.utils as dlu
import dLux.utils.geometry as dlg
import zodiax as zdx

from .opd import (
    BasisOPD,
    DEFAULT_ZERNIKE_INDICES,
    FourierRecipe,
    OPDRecipe,
    build_opds,
    opd_map,
    project_opd,
    ptt_defocus,
    sum_opds,
    zernike_opd,
)
from .optical_models import (
    AffineDistortion,
    PolynomialDistortion,
    distort_coords,
    relative_positions,
)


__all__ = [
    "JWST_CIRCUMSCRIBED_DIAMETER",
    "CLEARP_DEFAULT_PAD_FACTOR",
    "NIRISS_PUPIL_MAGNIFICATION",
    "CLEARP_PAR_RADIUS",
    "CLEARP_VANE_WIDTH",
    "CLEARP_VANE_ANGLES_DEG",
    "CLEARP_NOMINAL_SHIFT",
    "CLEARP_TRICONTAGON_MARGIN",
    "JWST_SEGMENT_NAMES",
    "JWST_SEGMENT_CENTERS_EXIT",
    "JWST_SEGMENT_VERTICES_EXIT",
    "soft_edge",
    "soft_circle_fixed",
    "soft_harmonic_disk",
    "soft_spider_safe",
    "soft_convex_polygon",
    "soft_ellipse",
    "prepare_camino_wfs_opd",
    "OTEPrimary",
    "ClearpPARMask",
    "SegmentPTTRecipe",
    "clearp_standard_opds",
    "save_clearp_opds",
    "load_clearp_opds",
    "BaseClearPupil",
    "DynamicClearPupil",
    "StaticClearPupil",
    "build_clearp_optics",
]


# ---------------------------------------------------------------------------
# Engineering & optical constants (metres / degrees, OTE exit-pupil frame)
# ---------------------------------------------------------------------------

JWST_CIRCUMSCRIBED_DIAMETER: float = 6.603464
CLEARP_DEFAULT_PAD_FACTOR: float = 1.2
NIRISS_INTERNAL_PUPIL_MM: float = 39.0
NIRISS_PUPIL_MAGNIFICATION: float = JWST_CIRCUMSCRIBED_DIAMETER / NIRISS_INTERNAL_PUPIL_MM

CLEARP_PAR_RADIUS: float = 6.0 * NIRISS_PUPIL_MAGNIFICATION
CLEARP_VANE_WIDTH: float = 2.0 * NIRISS_PUPIL_MAGNIFICATION
CLEARP_VANE_ANGLES_DEG: tuple[float, float, float] = (0.0, 120.0, 240.0)
CLEARP_NOMINAL_SHIFT: tuple[float, float] = (
    0.0243 * JWST_CIRCUMSCRIBED_DIAMETER,
    -0.0141 * JWST_CIRCUMSCRIBED_DIAMETER,
)
# 39-pixel Euclidean dilation of tricontagon.fits at 0.006456046 m/px (~3.8% of D).
CLEARP_TRICONTAGON_MARGIN: float = 39.0 * 0.006456046
JWST_NOMINAL_SEGMENT_F2F: float = 1.31

JWST_SEGMENT_NAMES: tuple[str, ...] = (
    "A1-1",
    "A2-2",
    "A3-3",
    "A4-4",
    "A5-5",
    "A6-6",
    "B1-7",
    "B2-9",
    "B3-11",
    "B4-13",
    "B5-15",
    "B6-17",
    "C1-8",
    "C2-10",
    "C3-12",
    "C4-14",
    "C5-16",
    "C6-18",
)

# Segment centres (x, y_ent) from Ball Aerospace 2220169 Rev B / C327693,
# converted to OTE exit pupil (x, -y_ent).
_JWST_SEGMENT_CENTERS_ENT = (
    (0.000000, 1.323500),
    (1.146185, 0.661750),
    (1.146185, -0.661750),
    (0.000000, -1.323500),
    (-1.146185, -0.661750),
    (-1.146185, 0.661750),
    (0.000000, 2.634719),
    (2.281734, 1.317360),
    (2.281734, -1.317359),
    (0.000000, -2.634719),
    (-2.281734, -1.317360),
    (-2.281734, 1.317360),
    (1.142963, 1.979670),
    (2.285926, 0.000000),
    (1.142963, -1.979670),
    (-1.142963, -1.979670),
    (-2.285926, 0.000000),
    (-1.142963, 1.979670),
)
JWST_SEGMENT_CENTERS_EXIT: tuple[tuple[float, float], ...] = tuple(
    (cx, -cy) for cx, cy in _JWST_SEGMENT_CENTERS_ENT
)

# Exact foreshortened 6-vertex segments from Ball Aerospace 2220169 Rev B / Lightsey,
# converted from entrance (x, y_ent) to OTE exit pupil (x, -y_ent).
_JWST_SEGMENT_VERTICES_ENT = (
    (
        (-0.38101, 0.667604),
        (-0.758826, 1.321999),
        (-0.38101, 1.976407),
        (0.38101, 1.976407),
        (0.758826, 1.321999),
        (0.38101, 0.667604),
    ),
    (
        (0.38765702, 0.66376634),
        (0.76547172, 1.31816209),
        (1.52111367, 1.31816784),
        (1.90212367, 0.65823916),
        (1.52429772, 0.00383691),
        (0.76866702, 0.00383766),
    ),
    (
        (0.76866702, -0.00383766),
        (1.52429772, -0.00383691),
        (1.90212367, -0.65823916),
        (1.52111367, -1.31816784),
        (0.76547172, -1.31816209),
        (0.38765702, -0.66376634),
    ),
    (
        (0.38101, -0.667604),
        (0.758826, -1.321999),
        (0.38101, -1.976407),
        (-0.38101, -1.976407),
        (-0.758826, -1.321999),
        (-0.38101, -0.667604),
    ),
    (
        (-0.38765702, -0.66376634),
        (-0.76547172, -1.31816209),
        (-1.52111367, -1.31816784),
        (-1.90212367, -0.65823916),
        (-1.52429772, -0.00383691),
        (-0.76866702, -0.00383766),
    ),
    (
        (-0.76866702, 0.00383766),
        (-1.52429772, 0.00383691),
        (-1.90212367, 0.65823916),
        (-1.52111367, 1.31816784),
        (-0.76547172, 1.31816209),
        (-0.38765702, 0.66376634),
    ),
    (
        (0.38101, 3.279674),
        (0.758826, 2.631791),
        (0.38101, 1.98402),
        (-0.38101, 1.98402),
        (-0.758826, 2.631791),
        (-0.38101, 3.279674),
    ),
    (
        (3.030786, 1.30987266),
        (2.65861086, 0.65873291),
        (1.90871672, 0.66204566),
        (1.52770672, 1.32197434),
        (1.89978486, 1.97305809),
        (2.649776, 1.96980134),
    ),
    (
        (2.649776, -1.96980134),
        (1.89978486, -1.97305809),
        (1.52770672, -1.32197434),
        (1.90871672, -0.66204566),
        (2.65861086, -0.65873291),
        (3.030786, -1.30987266),
    ),
    (
        (-0.38101, -3.279674),
        (-0.758826, -2.631791),
        (-0.38101, -1.98402),
        (0.38101, -1.98402),
        (0.758826, -2.631791),
        (0.38101, -3.279674),
    ),
    (
        (-3.030786, -1.30987266),
        (-2.65861086, -0.65873291),
        (-1.90871672, -0.66204566),
        (-1.52770672, -1.32197434),
        (-1.89978486, -1.97305809),
        (-2.649776, -1.96980134),
    ),
    (
        (-2.649776, 1.96980134),
        (-1.89978486, 1.97305809),
        (-1.52770672, 1.32197434),
        (-1.90871672, 0.66204566),
        (-2.65861086, 0.65873291),
        (-3.030786, 1.30987266),
    ),
    (
        (0.765201, 2.627516),
        (1.517956, 2.629178),
        (1.892896, 1.976441),
        (1.521076, 1.325812),
        (0.765454, 1.325807),
        (0.387649, 1.980196),
    ),
    (
        (2.6580961, 0.651074495),
        (3.03591294, 5.42172989e-07),
        (2.65809612, -0.651075523),
        (1.90872487, -0.654384457),
        (1.53090954, 8.90571587e-07),
        (1.90872454, 0.654384118),
    ),
    (
        (1.8928951, -1.97644151),
        (1.51795694, -2.62917746),
        (0.76520012, -2.62751652),
        (0.38764887, -1.98019646),
        (0.76545554, -1.32580611),
        (1.52107554, -1.32581188),
    ),
    (
        (-0.765201, -2.627516),
        (-1.517956, -2.629178),
        (-1.892896, -1.976441),
        (-1.521076, -1.325812),
        (-0.765454, -1.325807),
        (-0.387649, -1.980196),
    ),
    (
        (-2.6580961, -0.651074495),
        (-3.03591294, -5.42172990e-07),
        (-2.65809612, 0.651075523),
        (-1.90872487, 0.654384457),
        (-1.53090954, -8.90571587e-07),
        (-1.90872454, -0.654384118),
    ),
    (
        (-1.8928951, 1.97644151),
        (-1.51795694, 2.62917746),
        (-0.76520012, 2.62751652),
        (-0.38764887, 1.98019646),
        (-0.76545554, 1.32580611),
        (-1.52107554, 1.32581188),
    ),
)
JWST_SEGMENT_VERTICES_EXIT: tuple[tuple[tuple[float, float], ...], ...] = tuple(
    tuple((vx, -vy) for vx, vy in seg) for seg in _JWST_SEGMENT_VERTICES_ENT
)

# Mean opposite-flat widths for A, B, and C segment families (metres).
_SEGMENT_REGULAR_F2F = tuple(
    1.31249 if name[0] == "A" else (1.30593 if name[0] == "B" else 1.30351)
    for name in JWST_SEGMENT_NAMES
)


# ---------------------------------------------------------------------------
# Differentiable, tie-safe geometric primitives
# ---------------------------------------------------------------------------


def soft_edge(signed_inside: Array, clip_dist: float | Array, occulting: bool = False) -> Array:
    """Fixed-scale linear pixel-edge ramp on a signed inside distance field.

    Unlike ``dLux.utils.geometry.soften``, which normalises by the array's own
    ``min`` and ``max`` (coupling gradients globally when features narrow), this
    ramp depends strictly on the local signed distance ``d`` and ``clip_dist``.
    """
    d = -signed_inside if occulting else signed_inside
    return np.clip(0.5 + d / (2.0 * clip_dist), 0.0, 1.0)


def soft_circle_fixed(
    coords: Array,
    radius: float | Array,
    clip_dist: float | Array,
    occulting: bool = False,
) -> Array:
    """Differentiable circular aperture or occulter with smooth origin Hessian."""
    r = np.sqrt(coords[0] ** 2 + coords[1] ** 2 + 1e-30)
    return soft_edge(radius - r, clip_dist, occulting=occulting)


def soft_harmonic_disk(
    coords: Array,
    radius: float | Array,
    harmonics: Array | None,
    clip_dist: float | Array,
    occulting: bool = True,
) -> Array:
    """Differentiable disk with azimuthal Fourier boundary ``R(theta)``.

    ``harmonics`` has shape ``(2, n_harmonics)`` holding ``(cos_m, sin_m)`` in
    metres for ``m = 1 .. n_harmonics``, using the gradient-normalised signed
    distance ``(R(theta) - r) / sqrt(1 + (R'(theta) / r)**2)``.
    """
    if harmonics is None or harmonics.shape[-1] == 0:
        return soft_circle_fixed(coords, radius, clip_dist, occulting=occulting)
    x, y = coords[0], coords[1]
    r = np.sqrt(x**2 + y**2 + 1e-24)
    # Safe atan2 gradient at origin (where r << radius anyway)
    safe_x = np.where((x == 0) & (y == 0), 1.0, x)
    theta = np.arctan2(y, safe_x)
    orders = np.arange(1, harmonics.shape[-1] + 1, dtype=coords.dtype)[:, None, None]
    m_theta = orders * theta[None]
    c_m = harmonics[0][:, None, None]
    s_m = harmonics[1][:, None, None]
    r_theta = radius + np.sum(c_m * np.cos(m_theta) + s_m * np.sin(m_theta), axis=0)
    dr_dtheta = np.sum(orders * (-c_m * np.sin(m_theta) + s_m * np.cos(m_theta)), axis=0)
    grad_norm = np.sqrt(1.0 + (dr_dtheta / np.maximum(r, 1e-6)) ** 2)
    return soft_edge((r_theta - r) / grad_norm, clip_dist, occulting=occulting)


def soft_spider_safe(
    coords: Array,
    width: float | Array,
    angles_deg: Array | tuple | list,
    clip_dist: float | Array,
    occulting: bool = True,
    offsets: Array | tuple | list | None = None,
) -> Array:
    """Differentiable multi-vane spider with per-arm widths/offsets and tie-safe JVP.

    ``angles_deg`` follows ``dLux``'s convention: ``0 deg`` points along ``-Y``,
    increasing counter-clockwise (so ``[0, 120, 240]`` places rays at ``-90 deg``,
    ``+150 deg``, and ``+30 deg`` CCW from ``+X``). ``width`` may be a scalar or a
    1D per-arm array in metres; ``offsets`` is an optional 1D array of lateral
    perpendicular offsets in metres in each arm's rotated frame.
    """
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=coords.dtype))
    widths = np.broadcast_to(np.asarray(width, dtype=coords.dtype), angles.shape)
    offs = (
        np.zeros_like(angles)
        if offsets is None
        else np.broadcast_to(np.asarray(offsets, dtype=coords.dtype), angles.shape)
    )

    def arm_step(min_d, arm_params):
        ang, w_arm, off_arm = arm_params
        rot = dlu.rotate_coords(coords, dlu.deg2rad(ang))
        dist_perp = np.abs(rot[0] - off_arm) - 0.5 * w_arm
        d = np.maximum(dist_perp, rot[1])
        return np.where(lax.stop_gradient(d < min_d), d, min_d), None

    init = np.full(coords.shape[1:], 1e9, dtype=coords.dtype)
    min_dist, _ = lax.scan(arm_step, init, (angles, widths, offs))
    return soft_edge(-min_dist, clip_dist, occulting=occulting)


def _polygon_signed_inside(coords: Array, vertices: Array) -> Array:
    """Exact signed inside distance (> 0 inside, < 0 outside) to a convex polygon."""
    v = np.asarray(vertices, dtype=coords.dtype)
    v_next = np.roll(v, -1, axis=0)
    area2 = np.sum(v[:, 0] * v_next[:, 1] - v[:, 1] * v_next[:, 0])
    v = np.where(area2 < 0, v[::-1], v)
    v_next = np.roll(v, -1, axis=0)
    edges = v_next - v
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    nx = edges[:, 1] / lengths
    ny = -edges[:, 0] / lengths

    def edge_step(max_out, edge_data):
        vx, vy, enx, eny = edge_data
        d_edge = (coords[0] - vx) * enx + (coords[1] - vy) * eny
        return np.where(lax.stop_gradient(d_edge > max_out), d_edge, max_out), None

    init = np.full(coords.shape[1:], -1e9, dtype=coords.dtype)
    sd_out, _ = lax.scan(edge_step, init, (v[:, 0], v[:, 1], nx, ny))
    return -sd_out


def soft_convex_polygon(
    coords: Array,
    vertices: Array,
    clip_dist: float | Array,
    occulting: bool = False,
) -> Array:
    """Differentiable convex polygon aperture or occulter from ordered vertices."""
    return soft_edge(_polygon_signed_inside(coords, vertices), clip_dist, occulting=occulting)


def soft_ellipse(
    coords: Array,
    center: Array | tuple,
    semi_axes: Array | tuple,
    angle_deg: float | Array,
    clip_dist: float | Array,
    occulting: bool = True,
) -> Array:
    """Differentiable rotated ellipse using first-order Euclidean edge distance."""
    center_arr = np.asarray(center, dtype=coords.dtype)
    shifted = coords - center_arr[:, None, None]
    rotated = dlu.rotate_coords(shifted, -np.deg2rad(angle_deg))
    a = np.asarray(semi_axes[0], dtype=coords.dtype)
    b = np.asarray(semi_axes[1], dtype=coords.dtype)
    u = rotated[0] / a
    v = rotated[1] / b
    r = np.sqrt(u**2 + v**2 + 1e-24)
    grad_r = np.sqrt((u / a) ** 2 + (v / b) ** 2 + 1e-24) / r
    return soft_edge((1.0 - r) / grad_r, clip_dist, occulting=occulting)


def _dilated_tricontagon(
    coords: Array,
    margin: float | Array,
    clip_dist: float | Array,
) -> Array:
    """Differentiable 30-sided outer primary stop dilated radially by ``margin`` m."""
    verts_all = np.asarray(JWST_SEGMENT_VERTICES_EXIT, dtype=coords.dtype)
    center_fill = -dlg.reg_polygon_distance(coords, 6, 0.80) + margin

    @jax.checkpoint
    def seg_step(best_in, v):
        v_next = np.roll(v, -1, axis=0)
        edges = v_next - v
        elen = np.hypot(edges[:, 0], edges[:, 1])
        area2 = np.sum(v[:, 0] * v_next[:, 1] - v[:, 1] * v_next[:, 0])
        sgn = np.where(area2 < 0, -1.0, 1.0)
        nx = sgn * edges[:, 1] / elen
        ny = -sgn * edges[:, 0] / elen

        def e_step(carry, edge_vars):
            min_eseg, max_n = carry
            vx, vy, ex, ey, el2, enx, eny = edge_vars
            dx = coords[0] - vx
            dy = coords[1] - vy
            t = np.clip((dx * ex + dy * ey) / el2, 0.0, 1.0)
            ds = np.hypot(dx - t * ex, dy - t * ey)
            dn = dx * enx + dy * eny
            return (
                np.where(lax.stop_gradient(ds < min_eseg), ds, min_eseg),
                np.where(lax.stop_gradient(dn > max_n), dn, max_n),
            ), None

        init = (
            np.full(coords.shape[1:], 1e9, dtype=coords.dtype),
            np.full(coords.shape[1:], -1e9, dtype=coords.dtype),
        )
        (min_eseg, max_n), _ = lax.scan(
            e_step,
            init,
            (v[:, 0], v[:, 1], edges[:, 0], edges[:, 1], elen**2, nx, ny),
        )
        sd_in = np.where(max_n <= 0, min_eseg, -min_eseg) + margin
        return np.where(lax.stop_gradient(sd_in > best_in), sd_in, best_in), None

    best_in, _ = lax.scan(seg_step, center_fill, verts_all)
    return soft_edge(best_in, clip_dist, occulting=False)


# ---------------------------------------------------------------------------
# Camino / WSS OTE input wavefront transfer to NIRISS exit pupil
# ---------------------------------------------------------------------------


def _resample_centered(arr: onp.ndarray, npixels: int) -> onp.ndarray:
    """Resample a square pupil map onto ``(npixels, npixels)`` preserving centres."""
    n_in = arr.shape[0]
    if n_in == npixels:
        return arr
    if n_in % npixels == 0:
        factor = n_in // npixels
        return arr.reshape(npixels, factor, npixels, factor).mean(axis=(1, 3))
    # Map pixel-centre coordinates [-0.5*D, +0.5*D] linearly into input indices
    idx_out = (onp.arange(npixels, dtype=float) - (npixels - 1) / 2.0) * (n_in / npixels) + (
        (n_in - 1) / 2.0
    )
    yy, xx = onp.meshgrid(idx_out, idx_out, indexing="ij")
    coords = np.stack([np.asarray(yy), np.asarray(xx)], axis=0)
    return onp.asarray(map_coordinates(np.asarray(arr), coords, order=1, mode="nearest"))


def prepare_camino_wfs_opd(
    camino_opd_ent,
    sensing_si_opd_ent=None,
    *,
    npixels: int = 1024,
    ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER,
    si_diameter: float | None = None,
    pad_factor: float = CLEARP_DEFAULT_PAD_FACTOR,
    diameter: float | None = None,
    ote_shift: tuple[float, float] = (0.0, 0.0),
    support=None,
    project_z1_z4: bool = True,
) -> Array:
    """Transfer a ``camino`` (or MAST WSS) entrance-pupil OPD to ``amigo`` exit pupil.

    Parameters
    ----------
    camino_opd_ent : array-like, shape ``(N, N)``, metres
        Retrieved ``camino`` ``aberrations_shared`` (or WSS ``RESULT_PHASE`` in m)
        spanning ``[-0.5 * ote_diameter, +0.5 * ote_diameter]`` in the JWST OTE
        entrance-pupil frame (``+X = +V2``, ``+Y = +V3``).
    sensing_si_opd_ent : array-like or None, metres
        NIRCam sensing-point SI WFE (``wss_target_phase_fp1.fits`` or ``_fp6`` in m,
        entrance-pupil frame) to subtract before projecting out ``Z1..Z4``.
    npixels : int = 1024
        Target ``amigo`` pupil grid size.
    ote_diameter : float = 6.603464
        Physical JWST OTE circumscribed diameter in metres spanned by ``camino_opd_ent``.
    pad_factor : float = 1.2
        Output pupil grid padding factor relative to ``ote_diameter`` when ``diameter``
        is not supplied explicitly.
    diameter : float or None = None
        Explicit output wavefront grid width in metres (overrides ``pad_factor * ote_diameter``).
    ote_shift : tuple[float, float] = (0.0, 0.0)
        Optional ``(shift_x, shift_y)`` OTE centre offset in metres in the exit pupil.
    support : array-like of bool or None
        Entrance-pupil support mask on ``camino_opd_ent``'s grid. If ``None``,
        inferred from ``camino_opd_ent != 0`` (falling back to the circular disc).
    project_z1_z4 : bool = True
        Project out Noll ``Z1..Z4`` (piston, tip, tilt, defocus), which are
        degenerate with ``camino``'s weak-lens defocus and centroid parameters.

    Returns
    -------
    wfs_opd : jax.Array, shape ``(1, npixels, npixels)``, metres
        Frozen OTE wavefront in ``amigo``'s padded exit-pupil ``(1, npixels, npixels)``
        window convention (Y-flipped via ``y_ent = -(y_exit - sy)`` with ``+1`` sign,
        matching ``camino``'s ``opd_phase_sign = -1`` under ``amigo``'s ``add_opd(-opd)``).
    """
    opd_ent = onp.asarray(camino_opd_ent, dtype=float)
    if opd_ent.ndim != 2 or opd_ent.shape[0] != opd_ent.shape[1]:
        raise ValueError("camino_opd_ent must be a square 2D array in metres")
    n_in = opd_ent.shape[0]
    out_diameter = float(ote_diameter) * float(pad_factor) if diameter is None else float(diameter)
    sx, sy = float(ote_shift[0]), float(ote_shift[1])

    if sensing_si_opd_ent is not None:
        si_ent = onp.asarray(sensing_si_opd_ent, dtype=float)
        if si_ent.ndim != 2 or si_ent.shape[0] != si_ent.shape[1]:
            raise ValueError("sensing_si_opd_ent must be a square 2D array in metres")
        si_diam = float(ote_diameter) if si_diameter is None else float(si_diameter)
        if abs(si_diam - ote_diameter) < 1e-12:
            opd_ent = opd_ent - _resample_centered(si_ent, n_in)
        else:
            n_si = si_ent.shape[0]
            xy_in = (onp.arange(n_in, dtype=float) - (n_in - 1) / 2.0) * (ote_diameter / n_in)
            idx_si = xy_in * (n_si / si_diam) + (n_si - 1) / 2.0
            rr_si, cc_si = onp.meshgrid(idx_si, idx_si, indexing="ij")
            si_resamp = onp.asarray(
                map_coordinates(
                    np.asarray(si_ent),
                    np.stack([np.asarray(rr_si), np.asarray(cc_si)], axis=0),
                    order=1,
                    mode="constant",
                    cval=0.0,
                )
            )
            opd_ent = opd_ent - si_resamp

    if support is None:
        supp = opd_ent != 0.0
        if not onp.any(supp):
            coords_in = onp.asarray(dlu.pixel_coords(n_in, ote_diameter))
            supp = onp.hypot(coords_in[0], coords_in[1]) <= 0.5 * ote_diameter
    else:
        supp = onp.asarray(support, dtype=bool)
        if supp.shape != (n_in, n_in):
            raise ValueError("support must match camino_opd_ent shape")

    if project_z1_z4:
        coords_in = dlu.pixel_coords(n_in, ote_diameter)
        z14 = onp.asarray(dlu.zernike_basis([1, 2, 3, 4], coords_in, ote_diameter))
        design = z14[:, supp].T
        coeffs, *_ = onp.linalg.lstsq(design, opd_ent[supp], rcond=None)
        opd_ent = onp.where(supp, opd_ent - onp.tensordot(coeffs, z14, axes=1), 0.0)
    else:
        opd_ent = onp.where(supp, opd_ent, 0.0)

    # Exact fast path when grids coincide with zero padding and zero OTE shift
    if n_in == npixels and abs(out_diameter - ote_diameter) < 1e-12 and sx == 0.0 and sy == 0.0:
        opd_exit = onp.flipud(opd_ent)
        return lax.stop_gradient(np.asarray(opd_exit)[None])

    # Map padded exit-pupil coordinates (x_exit, y_exit) -> entrance OTE indices,
    # using mask-normalised bilinear interpolation with zero padding outside support.
    xy_out = (onp.arange(npixels, dtype=float) - (npixels - 1) / 2.0) * (out_diameter / npixels)
    x_ent_1d = xy_out - sx
    y_ent_1d = -(xy_out - sy)
    col_in_1d = x_ent_1d * (n_in / ote_diameter) + (n_in - 1) / 2.0
    row_in_1d = y_ent_1d * (n_in / ote_diameter) + (n_in - 1) / 2.0
    rr_in, cc_in = onp.meshgrid(row_in_1d, col_in_1d, indexing="ij")
    sample_coords = np.stack([np.asarray(rr_in), np.asarray(cc_in)], axis=0)

    supp_f = supp.astype(float)
    num = onp.asarray(
        map_coordinates(
            np.asarray(opd_ent * supp_f), sample_coords, order=1, mode="constant", cval=0.0
        )
    )
    den = onp.asarray(
        map_coordinates(np.asarray(supp_f), sample_coords, order=1, mode="constant", cval=0.0)
    )
    opd_exit = onp.where(den > 1e-6, num / onp.maximum(den, 1e-6), 0.0)
    return lax.stop_gradient(np.asarray(opd_exit)[None])


# ---------------------------------------------------------------------------
# Modular OTE exit pupil & NIRISS CLEARP PAR mask components
# ---------------------------------------------------------------------------


class OTEPrimary(zdx.Base):
    """Differentiable 18-segment JWST OTE primary + SMSS struts in the exit pupil.

    Exposes both global OTE alignment/distortion (``shift``, ``rotation``,
    ``global_distortion``), per-segment positions/shapes (``segments``,
    ``distortion``), independent 3-strut geometry (``strut_widths``,
    ``strut_angles``, ``strut_offsets``), and flexible Flight V1 SMSS hardware
    parameters (``knuckle_pos``, ``knuckle_axes``, ``knuckle_tilt``,
    ``damper_width_scale``) so real flight data can refine approximate SMSS models.
    """

    shift: Array
    rotation: Array
    global_distortion: PolynomialDistortion
    segments: zdx.Map
    distortion: PolynomialDistortion
    strut_widths: Array
    strut_angles: Array
    strut_offsets: Array
    knuckle_pos: Array
    knuckle_axes: Array
    knuckle_tilt: Array
    damper_width_scale: Array
    f2f: Array
    ote_version: str = eqx.field(static=True)
    segment_shape: str = eqx.field(static=True)

    def __init__(
        self,
        segments=None,
        positions=None,
        shift=(0.0, 0.0),
        rotation=0.0,
        global_distortion=None,
        distortion=None,
        strut_widths=None,
        strut_angles=(0.0, 150.0, 210.0),
        strut_offsets=(0.0, 0.0, 0.0),
        knuckle_pos=(1.875, -0.0205),
        knuckle_axes=(0.242, 0.0960),
        knuckle_tilt=6.0,
        damper_width_scale=1.0,
        f2f=JWST_NOMINAL_SEGMENT_F2F,
        ote_version="flight",
        segment_shape="exact",
    ):
        if ote_version not in ("flight", "revw"):
            raise ValueError("ote_version must be 'flight' or 'revw'")
        if segment_shape not in ("exact", "regular"):
            raise ValueError("segment_shape must be 'exact' or 'regular'")

        shift_arr = np.asarray(shift, dtype=float)
        if shift_arr.shape != (2,):
            raise ValueError("shift must have shape (2,) in metres")

        if segments is None:
            nominal = np.asarray(JWST_SEGMENT_CENTERS_EXIT, dtype=float)
            basis = np.einsum("hi,ab->ibha", relative_positions(len(nominal)), np.eye(2))
            basis = basis.reshape(2 * (len(nominal) - 1), len(nominal), 2)
            seg_map = zdx.Map(x=np.zeros(basis.shape[0]), M=basis, b=nominal)
        elif isinstance(segments, zdx.Map):
            seg_map = segments
        else:
            nominal = np.asarray(segments, dtype=float)
            if nominal.shape != (18, 2):
                raise ValueError("segments must have shape (18, 2)")
            basis = np.einsum("hi,ab->ibha", relative_positions(18), np.eye(2))
            basis = basis.reshape(34, 18, 2)
            seg_map = zdx.Map(x=np.zeros(34), M=basis, b=nominal)

        if positions is not None:
            positions = np.asarray(positions, dtype=float)
            if positions.shape != seg_map.x.shape:
                raise ValueError("positions must match reduced coordinates in segments.x")
            seg_map = seg_map.set("x", positions)

        if strut_widths is None:
            w_vert = 0.110434 if ote_version == "flight" else 0.118870
            strut_widths = (w_vert, 0.122430, 0.122430)
        strut_widths = np.asarray(strut_widths, dtype=float)
        if strut_widths.shape == (2,):
            strut_widths = np.array([strut_widths[0], strut_widths[1], strut_widths[1]])
        if strut_widths.shape != (3,):
            raise ValueError("strut_widths must have shape (2,) or (3,)")

        strut_angles_arr = np.asarray(strut_angles, dtype=float)
        strut_offsets_arr = np.asarray(strut_offsets, dtype=float)
        if strut_angles_arr.shape != (3,) or strut_offsets_arr.shape != (3,):
            raise ValueError("strut_angles and strut_offsets must have shape (3,)")

        self.shift = shift_arr
        self.rotation = np.asarray(rotation, dtype=float)
        self.global_distortion = (
            AffineDistortion(n_holes=1) if global_distortion is None else global_distortion
        )
        self.segments = seg_map
        self.distortion = (
            AffineDistortion(n_holes=18) if distortion is None else distortion
        )
        self.strut_widths = strut_widths
        self.strut_angles = strut_angles_arr
        self.strut_offsets = strut_offsets_arr
        self.knuckle_pos = np.asarray(knuckle_pos, dtype=float)
        self.knuckle_axes = np.asarray(knuckle_axes, dtype=float)
        self.knuckle_tilt = np.asarray(knuckle_tilt, dtype=float)
        self.damper_width_scale = np.asarray(damper_width_scale, dtype=float)
        self.f2f = np.asarray(f2f, dtype=float)
        self.ote_version = ote_version
        self.segment_shape = segment_shape

    def transform_global(
        self, coords: Array, ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER
    ) -> Array:
        """Apply global OTE translation, CCW rotation, and affine/poly distortion."""
        radius = 0.5 * ote_diameter
        shifted = coords - self.shift[:, None, None]
        rotated = dlu.rotate_coords(shifted, -np.deg2rad(self.rotation))
        warped = distort_coords(
            rotated / radius,
            self.global_distortion.coefficients[0],
            self.global_distortion.powers,
        )
        return radius * warped

    def render_oversampled(
        self,
        coords: Array,
        clip_dist: float | Array,
        ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER,
    ) -> Array:
        """Evaluate OTE exit-pupil transmission on an oversampled coordinate grid."""
        ote_coords = self.transform_global(coords, ote_diameter=ote_diameter)
        centers = zdx.resolve(self.segments)
        nom_centers = np.asarray(JWST_SEGMENT_CENTERS_EXIT, dtype=coords.dtype)
        verts_exit = np.asarray(JWST_SEGMENT_VERTICES_EXIT, dtype=coords.dtype)
        reg_f2f = np.asarray(_SEGMENT_REGULAR_F2F, dtype=coords.dtype) * (
            self.f2f / JWST_NOMINAL_SEGMENT_F2F
        )
        powers = self.distortion.powers
        coeffs = self.distortion.coefficients

        @jax.checkpoint
        def seg_step(best_d, seg_inputs):
            c_fit, c_nom, v_nom, f2f_s, coeff_s = seg_inputs
            local = (ote_coords - c_fit[:, None, None]) / self.f2f
            warped = distort_coords(local, coeff_s, powers)
            ref_coords = c_nom[:, None, None] + self.f2f * warped
            if self.segment_shape == "exact":
                d_in = _polygon_signed_inside(ref_coords, v_nom)
            else:
                rmax = f2f_s / np.sqrt(3.0)
                d_in = -dlg.reg_polygon_distance(ref_coords - c_nom[:, None, None], 6, rmax)
            return np.where(lax.stop_gradient(d_in > best_d), d_in, best_d), None

        init = np.full(ote_coords.shape[1:], -1e9, dtype=coords.dtype)
        best_seg_d, _ = lax.scan(
            seg_step,
            init,
            (centers, nom_centers, verts_exit, reg_f2f, coeffs),
        )
        segs = soft_edge(best_seg_d, clip_dist, occulting=False)

        # Secondary Mirror Support Struts in OTE exit pupil (independent widths/angles/offsets)
        struts = soft_spider_safe(
            ote_coords,
            self.strut_widths,
            self.strut_angles,
            clip_dist,
            occulting=True,
            offsets=self.strut_offsets,
        )
        mask = segs * struts
        ws = self.damper_width_scale

        if self.ote_version == "revw":
            # Two rectangular damper blocks on the vertical strut (exit pupil y = -y_ent)
            y1_mid = -0.5 * (2.14627 + 2.36450)
            y2_mid = -0.5 * (2.48335 + 2.54445)
            b1_c = ote_coords - np.array([0.0, y1_mid], dtype=coords.dtype)[:, None, None]
            b2_c = ote_coords - np.array([0.0, y2_mid], dtype=coords.dtype)[:, None, None]
            d1 = dlg.rectangle_distance(b1_c, 2 * 0.082595 * ws, 2.36450 - 2.14627)
            d2 = dlg.rectangle_distance(b2_c, 2 * 0.069795 * ws, 2.54445 - 2.48335)
            b1 = soft_edge(-d1, clip_dist, occulting=True)
            b2 = soft_edge(-d2, clip_dist, occulting=True)
            return mask * b1 * b2

        # Flight V1 SMSS hardware: shifted upper-strut damper assembly + diagonal hinge knuckles
        v_damp_lo = np.stack(
            [
                ws * np.array([-0.0750, +0.0750, +0.0750, +0.0552, -0.0552, -0.0750]),
                np.array([-2.360, -2.360, -2.180, -2.102, -2.102, -2.180]),
            ],
            axis=-1,
        ).astype(coords.dtype)
        v_damp_hi = np.stack(
            [
                ws
                * np.array(
                    [-0.0846, -0.0766, +0.0766, +0.0846, +0.0846, +0.0750, -0.0750, -0.0846]
                ),
                np.array([-2.516, -2.575, -2.575, -2.516, -2.400, -2.350, -2.350, -2.400]),
            ],
            axis=-1,
        ).astype(coords.dtype)
        mask = (
            mask
            * soft_convex_polygon(ote_coords, v_damp_lo, clip_dist, occulting=True)
            * soft_convex_polygon(ote_coords, v_damp_hi, clip_dist, occulting=True)
        )
        rt3_2 = np.sqrt(3.0) / 2.0
        par0, perp0 = self.knuckle_pos[0], self.knuckle_pos[1]
        for sgn, base_ang in ((1.0, 60.0), (-1.0, 120.0)):
            cx_k = sgn * (0.5 * par0 + rt3_2 * perp0)
            cy_k = rt3_2 * par0 - 0.5 * perp0
            knuckle = soft_ellipse(
                ote_coords,
                np.stack([cx_k, cy_k]),
                self.knuckle_axes,
                base_ang - sgn * self.knuckle_tilt,
                clip_dist,
                occulting=True,
            )
            cx_t = sgn * 0.5 * 0.811
            cy_t = rt3_2 * 0.811
            tab = soft_ellipse(
                ote_coords,
                (cx_t, cy_t),
                (0.045, 0.0698),
                base_ang,
                clip_dist,
                occulting=True,
            )
            mask = mask * knuckle * tab
        return mask

    def segment_supports(
        self,
        npixels: int,
        diameter: float = JWST_CIRCUMSCRIBED_DIAMETER * CLEARP_DEFAULT_PAD_FACTOR,
        ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER,
    ) -> Array:
        """Boolean non-overlapping (18, npixels, npixels) support masks in exit pupil."""
        coords = self.transform_global(
            dlu.pixel_coords(npixels, diameter), ote_diameter=ote_diameter
        )
        centers = zdx.resolve(self.segments)
        nom_centers = np.asarray(JWST_SEGMENT_CENTERS_EXIT, dtype=coords.dtype)
        verts_exit = np.asarray(JWST_SEGMENT_VERTICES_EXIT, dtype=coords.dtype)
        reg_f2f = np.asarray(_SEGMENT_REGULAR_F2F, dtype=coords.dtype) * (
            self.f2f / JWST_NOMINAL_SEGMENT_F2F
        )

        def eval_one(c_fit, c_nom, v_nom, f2f_s, coeff_s):
            local = (coords - c_fit[:, None, None]) / self.f2f
            warped = distort_coords(local, coeff_s, self.distortion.powers)
            ref_coords = c_nom[:, None, None] + self.f2f * warped
            if self.segment_shape == "exact":
                return _polygon_signed_inside(ref_coords, v_nom) > 0
            rmax = f2f_s / np.sqrt(3.0)
            return dlg.reg_polygon_distance(ref_coords - c_nom[:, None, None], 6, rmax) < 0

        raw = vmap(eval_one)(
            centers, nom_centers, verts_exit, reg_f2f, self.distortion.coefficients
        )
        return dlu.non_redundant_support(raw.astype(float))


class ClearpPARMask(zdx.Base):
    """Differentiable NIRISS CLEARP Pupil Alignment Reference (PAR) mask.

    Provides flexible real-data geometry parameters:
    - ``shift``: ``(shift_x, shift_y)`` in metres in the OTE exit-pupil plane;
    - ``rotation``: counter-clockwise rotation in degrees (matching POPPY/``PWCPOS``);
    - ``par_offset``: ``(dx, dy)`` eccentricity of the central PAR disk relative to
      the spider hub / outer stop;
    - ``par_radius`` and ``par_harmonics`` (shape ``(2, n_harmonics)``): nominal
      radius plus azimuthal Fourier boundary ``R(theta)``;
    - ``vane_widths``, ``vane_angles``, ``vane_offsets``: independent ``(3,)``
      widths, angles, and lateral offsets for the three PAR support vanes;
    - ``distortion``: polynomial pupil-relay coordinate map (``AffineDistortion``
      by default);
    - ``outer_stop``: ``"tricontagon"`` (default), ``"circular"``, or ``"none"``.
    """

    shift: Array
    rotation: Array
    par_offset: Array
    par_radius: Array
    par_harmonics: Array
    vane_widths: Array
    vane_angles: Array
    vane_offsets: Array
    tricontagon_margin: Array
    distortion: PolynomialDistortion
    outer_stop: str = eqx.field(static=True)
    tricontagon_rotates: bool = eqx.field(static=True)

    def __init__(
        self,
        shift=CLEARP_NOMINAL_SHIFT,
        rotation=0.0,
        par_offset=(0.0, 0.0),
        par_radius=CLEARP_PAR_RADIUS,
        par_harmonics=None,
        n_par_harmonics: int = 4,
        vane_width=CLEARP_VANE_WIDTH,
        vane_widths=None,
        vane_angles=CLEARP_VANE_ANGLES_DEG,
        vane_offsets=(0.0, 0.0, 0.0),
        tricontagon_margin=CLEARP_TRICONTAGON_MARGIN,
        distortion=None,
        outer_stop="tricontagon",
        tricontagon_rotates: bool = True,
    ):
        if outer_stop not in ("tricontagon", "circular", "none"):
            raise ValueError("outer_stop must be 'tricontagon', 'circular', or 'none'")
        shift = np.asarray(shift, dtype=float)
        par_offset = np.asarray(par_offset, dtype=float)
        if shift.shape != (2,) or par_offset.shape != (2,):
            raise ValueError("shift and par_offset must have shape (2,) in metres")

        vane_angles = np.asarray(vane_angles, dtype=float)
        if vane_angles.ndim != 1 or len(vane_angles) < 1:
            raise ValueError("vane_angles must be a 1D array of angles in degrees")

        raw_w = vane_width if vane_widths is None else vane_widths
        widths_arr = np.broadcast_to(np.asarray(raw_w, dtype=float), vane_angles.shape).copy()
        offs_arr = np.broadcast_to(
            np.asarray(vane_offsets, dtype=float), vane_angles.shape
        ).copy()

        if par_harmonics is None:
            if n_par_harmonics < 0:
                raise ValueError("n_par_harmonics must be non-negative")
            harm_arr = np.zeros((2, n_par_harmonics), dtype=float)
        else:
            harm_arr = np.asarray(par_harmonics, dtype=float)
            if harm_arr.ndim != 2 or harm_arr.shape[0] != 2:
                raise ValueError("par_harmonics must have shape (2, n_harmonics)")

        self.shift = shift
        self.rotation = np.asarray(rotation, dtype=float)
        self.par_offset = par_offset
        self.par_radius = np.asarray(par_radius, dtype=float)
        self.par_harmonics = harm_arr
        self.vane_widths = widths_arr
        self.vane_angles = vane_angles
        self.vane_offsets = offs_arr
        self.tricontagon_margin = np.asarray(tricontagon_margin, dtype=float)
        self.distortion = (
            AffineDistortion(n_holes=1) if distortion is None else distortion
        )
        self.outer_stop = outer_stop
        self.tricontagon_rotates = bool(tricontagon_rotates)

    @property
    def vane_width(self) -> Array:
        """Mean PAR vane width in metres (convenience read property)."""
        return self.vane_widths.mean()

    def transform_coords(
        self, coords: Array, ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER
    ) -> Array:
        """Map exit-pupil coordinates into the shifted, rotated CLEARP frame."""
        radius = 0.5 * ote_diameter
        shifted = coords - self.shift[:, None, None]
        # Negate angle because dLux rotate_coords(+theta) rotates features CW,
        # whereas POPPY / PWCPOS positive rotation is CCW.
        rotated = dlu.rotate_coords(shifted, -np.deg2rad(self.rotation))
        warped = distort_coords(
            rotated / radius, self.distortion.coefficients[0], self.distortion.powers
        )
        return radius * warped

    def render_oversampled(
        self,
        coords: Array,
        clip_dist: float | Array,
        ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER,
    ) -> Array:
        """Evaluate CLEARP mask transmission on an oversampled coordinate grid."""
        local = self.transform_coords(coords, ote_diameter=ote_diameter)
        disk_coords = local - self.par_offset[:, None, None]
        par_disk = soft_harmonic_disk(
            disk_coords,
            self.par_radius,
            self.par_harmonics,
            clip_dist,
            occulting=True,
        )
        vanes = soft_spider_safe(
            local,
            self.vane_widths,
            self.vane_angles,
            clip_dist,
            occulting=True,
            offsets=self.vane_offsets,
        )
        mask = par_disk * vanes
        if self.outer_stop == "circular":
            mask = mask * soft_circle_fixed(
                local, 0.5 * ote_diameter, clip_dist, occulting=False
            )
        elif self.outer_stop == "tricontagon":
            stop_coords = (
                local
                if self.tricontagon_rotates
                else coords - self.shift[:, None, None]
            )
            mask = mask * _dilated_tricontagon(stop_coords, self.tricontagon_margin, clip_dist)
        return mask


# ---------------------------------------------------------------------------
# Full-pupil, NCPA, & 18-segment OPD construction recipes compatible with amigo
# ---------------------------------------------------------------------------


class SegmentPTTRecipe(OPDRecipe):
    """Per-segment OTE piston/tip/tilt modes on the full CLEARP pupil window.

    Builds ``18 * 3 = 54`` local ``(1, x - x_s, y - y_s)`` planes masked to each
    primary mirror segment's non-redundant support, then projects out global
    piston, tip, tilt, and defocus under the ``OTE x CLEARP`` pupil metric via
    ``OPDRecipe.build`` (yielding 50 orthonormal, 1-nm-RMS modes).
    """

    sharing: tuple = eqx.field(default=("program",), kw_only=True, static=True)

    def component(self, aperture):
        ote_diam = getattr(aperture, "ote_diameter", JWST_CIRCUMSCRIBED_DIAMETER)
        if hasattr(aperture, "ote"):
            supports = aperture.ote.segment_supports(
                aperture.npixels, diameter=aperture.diameter, ote_diameter=ote_diam
            )
            centers = np.asarray(zdx.resolve(aperture.ote.segments)) + np.asarray(
                aperture.ote.shift
            )[None]
        else:
            ote_sh = getattr(aperture, "ote_shift", (0.0, 0.0))
            ote_rot = getattr(aperture, "ote_rotation", 0.0)
            ote = OTEPrimary(shift=ote_sh, rotation=ote_rot)
            supports = ote.segment_supports(
                aperture.npixels, diameter=aperture.diameter, ote_diameter=ote_diam
            )
            centers = np.asarray(JWST_SEGMENT_CENTERS_EXIT) + np.asarray(ote_sh)[None]

        coords = dlu.pixel_coords(aperture.npixels, aperture.diameter)
        modes = []
        for idx in range(len(centers)):
            supp = supports[idx].astype(float)
            dx = (coords[0] - centers[idx, 0]) / (0.5 * JWST_NOMINAL_SEGMENT_F2F)
            dy = (coords[1] - centers[idx, 1]) / (0.5 * JWST_NOMINAL_SEGMENT_F2F)
            modes.extend([supp, dx * supp, dy * supp])
        basis = np.stack(modes, axis=0)
        return BasisOPD(basis), (1, basis.shape[0])


def _extract_ote_pose(aperture) -> tuple[Array, Array]:
    """Return ``(ote_shift, ote_rotation_deg)`` for either Dynamic or Static pupils."""
    if hasattr(aperture, "ote"):
        return np.asarray(aperture.ote.shift, dtype=float), np.asarray(
            aperture.ote.rotation, dtype=float
        )
    sh = getattr(aperture, "ote_shift", (0.0, 0.0))
    rot = getattr(aperture, "ote_rotation", 0.0)
    return np.asarray(sh, dtype=float), np.asarray(rot, dtype=float)


def clearp_standard_opds(
    aperture,
    fourier_modes: int | None = None,
    zernike_indices: tuple = DEFAULT_ZERNIKE_INDICES,
    include_segment_ptt: bool = True,
    orthogonalise_ptt: bool = False,
    wfs_opd: Array | None = None,
    include_ncpa: bool = False,
    ncpa_zernikes: tuple = tuple(range(11, 23)),
    ncpa_sharing: tuple = (),
    rtol: float = 1e-8,
):
    """Construct CLEARP OPD components (optional frozen ``wfs`` + ``ncpa`` + drift).

    Follows ``amigo.opd.standard_opds`` on the single full-pupil window
    ``(1, npixels, npixels)``, making ``DynamicClearPupil`` and
    ``StaticClearPupil`` drop-in compatible with ``AMIOptics(pupil_mask=...)``,
    ``AMIOptics.for_filter(...)``, and ``OPDCalibration``:
    - ``wfs`` (optional): frozen ``camino`` / WSS OTE input wavefront (no fitted
      parameters);
    - ``zernike`` (optional, shared by ``("filter",)``): per-filter low-order
      Zernikes (``Z5..Z10`` by default);
    - ``ncpa`` (optional, shared by ``ncpa_sharing``, default ``()``): static
      non-common-path aberration layer from the NIRCam WFS sensing field point to
      NIRISS ``SUB80``, orthogonalised under the ``OTE x CLEARP`` pupil metric
      against ``ptt_defocus`` and ``zernike``;
    - ``fourier`` (``()``): higher-spatial-frequency Fourier modes orthogonalised
      against ``ptt_defocus``, ``zernike``, ``ncpa`` (and ``ptt`` when
      ``orthogonalise_ptt=True``);
    - ``ptt`` (``("program",)``): 18-segment OTE piston/tip/tilt modes (also
      orthogonalised against ``zernike`` and ``ncpa`` when ``orthogonalise_ptt=True``).
    """
    if zernike_indices and (
        any(j < 5 for j in zernike_indices) or len(set(zernike_indices)) != len(zernike_indices)
    ):
        raise ValueError("zernike_indices must contain distinct Noll indices >= 5")
    if not zernike_indices and not include_ncpa:
        raise ValueError("Supply non-empty zernike_indices or set include_ncpa=True")
    if fourier_modes is None:
        fourier_modes = 7 if include_ncpa else 5

    transmission = (
        aperture.transmission
        if isinstance(aperture, StaticClearPupil)
        else aperture.calc_mask()
    )
    if transmission.ndim == 2:
        transmission = transmission[None]
    coords = dlu.pixel_coords(aperture.npixels, aperture.diameter)[None]
    ote_diam = getattr(aperture, "ote_diameter", JWST_CIRCUMSCRIBED_DIAMETER)
    ote_sh, ote_rot = _extract_ote_pose(aperture)
    shifted_z = coords - ote_sh[None, :, None, None]
    z_coords = dlu.rotate_coords(shifted_z[0], -np.deg2rad(ote_rot))[None]
    # Expand Zernike unit-disc support by 0.5% so B-segment corner tips at r = 0.5 * D
    # never suffer discontinuous rho <= 1 boundary truncation.
    zern_diam = 1.005 * ote_diam
    weights = transmission**2

    opds = {}
    if wfs_opd is None and aperture.opds and "wfs" in aperture.opds:
        wfs_opd = aperture.opds["wfs"]
    if wfs_opd is not None:
        wfs_arr = np.asarray(wfs_opd, dtype=float)
        if wfs_arr.ndim == 2:
            wfs_arr = wfs_arr[None]
        if wfs_arr.shape != (1, aperture.npixels, aperture.npixels):
            raise ValueError("wfs_opd must have shape (npixels, npixels) or (1, npixels, npixels)")
        opds["wfs"] = lax.stop_gradient(wfs_arr)

    gauge = ptt_defocus(coords)
    null_blocks = []
    sharing = []

    if zernike_indices:
        global_basis = zernike_opd(z_coords, zernike_indices, zern_diam).M
        global_basis = project_opd(global_basis, gauge, weights)
        mapping = opd_map(global_basis, weights, rtol=rtol).set("s", np.array(1e-9))
        opds["zernike"] = zdx.Map(x=mapping, M=global_basis)
        null_blocks.append(global_basis)
        sharing.append(("zernike_coeffs", ("filter",)))

    if include_ncpa:
        if (
            not ncpa_zernikes
            or any(j < 5 for j in ncpa_zernikes)
            or len(set(ncpa_zernikes)) != len(ncpa_zernikes)
        ):
            raise ValueError("ncpa_zernikes must contain distinct Noll indices >= 5")
        raw_ncpa = zernike_opd(z_coords, ncpa_zernikes, zern_diam).M
        ncpa_null = np.concatenate([gauge, *null_blocks]) if null_blocks else gauge
        ncpa_basis = project_opd(raw_ncpa, ncpa_null, weights)
        ncpa_map = opd_map(ncpa_basis, weights, null=ncpa_null, rtol=rtol).set("s", np.array(1e-9))
        ncpa_ortho = np.einsum("km,mhwc->khwc", ncpa_map.M, ncpa_basis)
        opds["ncpa"] = zdx.Map(x=ncpa_map, M=ncpa_basis)
        null_blocks.append(ncpa_ortho)
        ncpa_group = (ncpa_sharing,) if isinstance(ncpa_sharing, str) else tuple(ncpa_sharing)
        sharing.append(("ncpa_coeffs", ncpa_group))

    ptt_built = None
    if include_segment_ptt:
        ptt_extra = (
            np.concatenate(null_blocks) if (orthogonalise_ptt and null_blocks) else None
        )
        ptt_built = SegmentPTTRecipe(rtol=rtol).build(aperture, extra_null=ptt_extra)
        if orthogonalise_ptt:
            ptt_ortho = np.einsum("km,mij->kij", ptt_built.x.M[:, 0, :], ptt_built.basis)[
                :, None
            ]
            null_blocks.append(ptt_ortho)

    extra_null = np.concatenate(null_blocks) if null_blocks else None
    n_null = 4 + (0 if extra_null is None else len(extra_null))
    if fourier_modes**2 <= n_null:
        raise ValueError(
            f"fourier_modes**2 ({fourier_modes**2}) must exceed "
            f"total gauge + orthogonalised constraints ({n_null})"
        )

    fourier = FourierRecipe(n_modes=fourier_modes, rtol=rtol).build(
        aperture, extra_null=extra_null
    )
    opds = (
        {k: opds[k] for k in ("wfs",) if k in opds}
        | {"fourier": fourier}
        | {k: v for k, v in opds.items() if k != "wfs"}
    )
    sharing = [("fourier_coeffs", ()), *sharing]

    if ptt_built is not None:
        opds["ptt"] = ptt_built
        sharing.append(("ptt_coeffs", ("program",)))

    fitted_names = [name for name in opds if name != "wfs"]
    aliases = {
        **dict(aperture.alias or ()),
        **{name + "_coeffs": f"opds.{name}.x.x" for name in fitted_names},
    }
    result = copy(aperture)
    object.__setattr__(result, "opds", opds)
    object.__setattr__(result, "alias", tuple(sorted(aliases.items())))
    object.__setattr__(result, "opd_sharing", tuple(sharing))
    result.validate_aliases()
    return result


def save_clearp_opds(path, aperture, **extra):
    """Persist CLEARP transmission, grid metadata, and all OPD bases/maps without pickle.

    Stores every sampled basis and eigendecomposition matrix explicitly so Mac CPU
    and OzSTAR GPU sessions reload bit-identical NCPA, Zernike, Fourier, PTT, and
    frozen ``wfs`` components without ``eigh`` sign or degenerate-pair rotations.
    """
    from .opd import FourierOPD

    opds = aperture.opds or {}
    transmission = (
        aperture.transmission
        if isinstance(aperture, StaticClearPupil)
        else aperture.calc_mask()
    )
    ote_sh, ote_rot = _extract_ote_pose(aperture)
    payload = {
        "npixels": onp.array(int(aperture.npixels)),
        "diameter": onp.array(float(aperture.diameter)),
        "ote_diameter": onp.array(
            float(getattr(aperture, "ote_diameter", JWST_CIRCUMSCRIBED_DIAMETER))
        ),
        "pad_factor": onp.array(float(getattr(aperture, "pad_factor", 1.0))),
        "ote_shift": onp.asarray(ote_sh, dtype=float),
        "ote_rotation": onp.array(float(ote_rot)),
        "normalise": onp.array(bool(aperture.normalise)),
        "transmission": onp.asarray(transmission, dtype=float),
        "opd_names": onp.array(list(opds.keys()), dtype="U32"),
        "sharing_keys": onp.array([k for k, _ in (aperture.opd_sharing or ())], dtype="U32"),
        "sharing_vals": onp.array(
            [":".join(v) for _, v in (aperture.opd_sharing or ())], dtype="U64"
        ),
    }
    for name, comp in opds.items():
        if name == "wfs":
            payload["wfs_array"] = onp.asarray(comp, dtype=float)
        elif isinstance(comp, FourierOPD):
            payload[f"{name}_kind"] = onp.array("fourier", dtype="U16")
            payload[f"{name}_n"] = onp.array(int(comp.kx.shape[1]))
            payload[f"{name}_size"] = onp.array(int(comp.kx.shape[0]))
            payload[f"{name}_M"] = onp.asarray(comp.x.M, dtype=float)
            payload[f"{name}_x"] = onp.asarray(comp.x.x, dtype=float)
        elif isinstance(comp, BasisOPD):
            payload[f"{name}_kind"] = onp.array("basis", dtype="U16")
            payload[f"{name}_basis"] = onp.asarray(comp.basis, dtype=float)
            payload[f"{name}_M"] = onp.asarray(comp.x.M, dtype=float)
            payload[f"{name}_x"] = onp.asarray(comp.x.x, dtype=float)
        elif isinstance(comp, zdx.Map):
            payload[f"{name}_kind"] = onp.array("map", dtype="U16")
            payload[f"{name}_shapes"] = onp.asarray(comp.M, dtype=float)
            payload[f"{name}_M"] = onp.asarray(comp.x.M, dtype=float)
            payload[f"{name}_x"] = onp.asarray(comp.x.x, dtype=float)
        else:
            raise TypeError(f"Unsupported OPD component type for {name!r}: {type(comp)}")
    payload.update(extra)
    onp.savez(path, **payload)


def load_clearp_opds(path) -> "StaticClearPupil":
    """Reload a portable ``StaticClearPupil`` saved by ``save_clearp_opds``."""
    from .opd import FourierOPD

    with onp.load(path, allow_pickle=False) as data:
        npixels = int(data["npixels"])
        diameter = float(data["diameter"])
        ote_diameter = float(data["ote_diameter"])
        ote_shift = tuple(float(v) for v in data["ote_shift"])
        ote_rotation = float(data["ote_rotation"])
        normalise = bool(data["normalise"])
        transmission = onp.asarray(data["transmission"], dtype=float)
        opds = {}
        for raw_name in data["opd_names"]:
            name = str(raw_name)
            if name == "wfs":
                opds["wfs"] = lax.stop_gradient(np.asarray(data["wfs_array"], dtype=float))
                continue
            kind = str(data[f"{name}_kind"])
            cmap = zdx.Map(
                x=np.asarray(data[f"{name}_x"], dtype=float),
                M=np.asarray(data[f"{name}_M"], dtype=float),
                s=np.array(1e-9),
            )
            if kind == "fourier":
                opds[name] = FourierOPD(int(data[f"{name}_n"]), int(data[f"{name}_size"]), x=cmap)
            elif kind == "basis":
                opds[name] = BasisOPD(np.asarray(data[f"{name}_basis"], dtype=float), x=cmap)
            elif kind == "map":
                opds[name] = zdx.Map(x=cmap, M=np.asarray(data[f"{name}_shapes"], dtype=float))
        sharing = tuple(
            (str(k), tuple(str(v).split(":")) if str(v) else ())
            for k, v in zip(data["sharing_keys"], data["sharing_vals"])
        )
        aliases = {
            name + "_coeffs": f"opds.{name}.x.x" for name in opds if name != "wfs"
        }
        base_dyn = DynamicClearPupil(
            ote=OTEPrimary(shift=ote_shift, rotation=ote_rotation),
            npixels=npixels,
            ote_diameter=ote_diameter,
            diameter=diameter,
            normalise=normalise,
            opds=None,
        )
        pupil = StaticClearPupil(transmission=transmission, aperture=base_dyn)
        object.__setattr__(pupil, "opds", opds or None)
        object.__setattr__(pupil, "alias", tuple(sorted(aliases.items())))
        object.__setattr__(pupil, "opd_sharing", sharing)
        pupil.validate_aliases()
        return pupil


# ---------------------------------------------------------------------------
# Base, Dynamic, and Static CLEARP Aperture Layers (amigo paradigm)
# ---------------------------------------------------------------------------


class BaseClearPupil(dl.OpticalLayer, zdx.Module):
    """Shared OPD and amplitude-perturbation machinery for CLEARP pupil layers.

    Retains ``amigo``'s single-window ``corners = [[0, 0]]`` and ``size = npixels``
    layout plus ``dLux 0.14`` OPD sign convention (``wavefront.add_opd(-opd)``)
    so ``AMIOptics`` and ``amigo.opd`` work identically across NRM and CLEARP.
    """

    opds: dict | None = eqx.field(default=None, kw_only=True)
    opd_sharing: tuple | None = eqx.field(default=None, kw_only=True, static=True)
    amp_basis: Array | None = eqx.field(default=None, kw_only=True)
    amp_coeffs: Array | None = eqx.field(default=None, kw_only=True)
    corners: Array

    def __init__(
        self,
        npixels: int,
        diameter: float,
        ote_diameter: float = JWST_CIRCUMSCRIBED_DIAMETER,
        amplitude_orders=None,
        opds=None,
    ):
        self.corners = np.array([[0, 0]], dtype=int)
        self.opds = opds
        if amplitude_orders is not None:
            from .optical_models import get_noll_indices

            noll_inds = get_noll_indices(np.arange(amplitude_orders))
            coords = dlu.pixel_coords(npixels, diameter)
            basis = dlu.zernike_basis(noll_inds, coords, ote_diameter)
            self.amp_basis = basis[None]
            self.amp_coeffs = np.zeros((1, basis.shape[0]))
        else:
            self.amp_basis = None
            self.amp_coeffs = None

    def calc_transmission_factor(self, npixels: int | None = None) -> Array:
        npixels = self.npixels if npixels is None else npixels
        if self.amp_basis is not None:
            return 1.0 + dlu.eval_basis(self.amp_basis[0], self.amp_coeffs[0])
        return np.ones((npixels, npixels))

    @property
    def opd(self) -> Array:
        """Total OPD in metres on the ``(1, npixels, npixels)`` pupil window."""
        return sum_opds(self.opds, (1, self.size, self.size))

    def calc_aberrations(self, npixels: int | None = None) -> Array:
        """Return dense 2D OPD map in metres for wavefront propagation."""
        target = self.npixels if npixels is None else npixels
        if target != self.npixels:
            raise ValueError("Wavefront sampling must match pupil npixels")
        return self.opd[0]


class DynamicClearPupil(BaseClearPupil, dl.OpticalLayer):
    """Differentiable geometric-primitive JWST OTE + NIRISS CLEARP pupil layer.

    Evaluates ``OTEPrimary`` and ``ClearpPARMask`` jointly on an oversampled
    ``(npixels * oversample, npixels * oversample)`` grid before averaging each
    subpixel block, capturing subpixel edge intersections (such as the OTE
    vertical strut emerging from behind the shifted CLEARP vertical vane) with
    smooth, exact gradients across all geometric and NCPA/WFS parameters.
    """

    ote: OTEPrimary
    par: ClearpPARMask
    softness: Array
    normalise: bool
    ote_hi_cached: Array | None = eqx.field(default=None)
    size: int = eqx.field(static=True)
    npixels: int = eqx.field(static=True)
    diameter: float = eqx.field(static=True)
    ote_diameter: float = eqx.field(static=True)
    pad_factor: float = eqx.field(static=True)
    oversample: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        ote: OTEPrimary | None = None,
        par: ClearpPARMask | None = None,
        shift=CLEARP_NOMINAL_SHIFT,
        rotation=0.0,
        par_offset=(0.0, 0.0),
        par_radius=CLEARP_PAR_RADIUS,
        par_harmonics=None,
        vane_width=CLEARP_VANE_WIDTH,
        vane_widths=None,
        vane_angles=CLEARP_VANE_ANGLES_DEG,
        vane_offsets=(0.0, 0.0, 0.0),
        outer_stop="tricontagon",
        ote_version="flight",
        segment_shape="exact",
        ote_diameter=JWST_CIRCUMSCRIBED_DIAMETER,
        pad_factor=CLEARP_DEFAULT_PAD_FACTOR,
        diameter=None,
        npixels=1024,
        oversample=3,
        softness=0.5,
        normalise=True,
        amplitude_orders=None,
        wfs_opd=None,
        opds=None,
        fourier_modes=None,
        zernike_indices=DEFAULT_ZERNIKE_INDICES,
        include_segment_ptt=True,
        orthogonalise_ptt=False,
        include_ncpa=False,
        ncpa_zernikes=tuple(range(11, 23)),
        ncpa_sharing=(),
        alias=None,
        opd_sharing=None,
    ):
        if npixels < 8:
            raise ValueError("npixels must be at least 8")
        if oversample < 1:
            raise ValueError("oversample must be a positive integer")
        if pad_factor < 1.0 and diameter is None:
            raise ValueError("pad_factor must be >= 1.0")
        softness_arr = np.asarray(softness, dtype=float)
        if bool(softness_arr <= 0):
            raise ValueError("softness must be positive")

        self.ote_diameter = float(ote_diameter)
        if diameter is None:
            self.pad_factor = float(pad_factor)
            self.diameter = self.ote_diameter * self.pad_factor
        else:
            self.diameter = float(diameter)
            self.pad_factor = self.diameter / self.ote_diameter

        self.ote = (
            OTEPrimary(ote_version=ote_version, segment_shape=segment_shape)
            if ote is None
            else ote
        )
        self.par = (
            ClearpPARMask(
                shift=shift,
                rotation=rotation,
                par_offset=par_offset,
                par_radius=par_radius,
                par_harmonics=par_harmonics,
                vane_width=vane_width,
                vane_widths=vane_widths,
                vane_angles=vane_angles,
                vane_offsets=vane_offsets,
                outer_stop=outer_stop,
            )
            if par is None
            else par
        )
        self.softness = softness_arr
        self.normalise = bool(normalise)
        self.npixels = int(npixels)
        self.size = int(npixels)
        self.oversample = int(oversample)

        build_standard = opds == "standard"
        init_opds = None if build_standard else opds
        if not build_standard and wfs_opd is not None:
            wfs_arr = np.asarray(wfs_opd, dtype=float)
            if wfs_arr.ndim == 2:
                wfs_arr = wfs_arr[None]
            if wfs_arr.shape != (1, self.npixels, self.npixels):
                raise ValueError(
                    "wfs_opd must have shape (npixels, npixels) or (1, npixels, npixels)"
                )
            init_opds = {"wfs": lax.stop_gradient(wfs_arr), **dict(init_opds or ())}

        super().__init__(
            npixels=self.npixels,
            diameter=self.diameter,
            ote_diameter=self.ote_diameter,
            amplitude_orders=amplitude_orders,
            opds=init_opds,
        )
        default_aliases = {
            "shift": "par.shift",
            "rotation": "par.rotation",
            "par_offset": "par.par_offset",
            "par_radius": "par.par_radius",
            "par_harmonics": "par.par_harmonics",
            "vane_widths": "par.vane_widths",
            "vane_angles": "par.vane_angles",
            "vane_offsets": "par.vane_offsets",
            "ote_shift": "ote.shift",
            "ote_rotation": "ote.rotation",
            "segment_positions": "ote.segments.x",
            **dict(alias or ()),
        }
        self.alias = default_aliases

        if build_standard:
            built = clearp_standard_opds(
                self,
                fourier_modes=fourier_modes,
                zernike_indices=zernike_indices,
                include_segment_ptt=include_segment_ptt,
                orthogonalise_ptt=orthogonalise_ptt,
                wfs_opd=wfs_opd,
                include_ncpa=include_ncpa,
                ncpa_zernikes=ncpa_zernikes,
                ncpa_sharing=ncpa_sharing,
            )
            self.opds = built.opds
            self.alias = dict(built.alias or ())
            self.opd_sharing = built.opd_sharing
            if opd_sharing is not None:
                merged = dict(self.opd_sharing or ())
                merged.update(
                    {
                        k: (v,) if isinstance(v, str) else tuple(v)
                        for k, v in opd_sharing.items()
                    }
                )
                self.opd_sharing = tuple(merged.items())
        else:
            self.opds, self.alias, self.opd_sharing = build_opds(self, opd_sharing)

    @eqx.filter_jit
    def calc_mask(self, npixels=None, diameter=None, oversample=None) -> Array:
        """Render the combined ``OTE x CLEARP`` exit-pupil transmission array."""
        if npixels is not None and npixels != self.npixels:
            raise ValueError("Aperture sampling must match its fixed npixels")
        oversample = self.oversample if oversample is None else int(oversample)
        diam = self.diameter
        if diameter is not None:
            diam = eqx.error_if(
                np.asarray(diam, dtype=float),
                np.abs(diameter - self.diameter) > 1e-9,
                "Aperture diameter must match its configured diameter",
            )

        n_hi = self.npixels * oversample
        px_hi = diam / n_hi
        coords_hi = dlu.pixel_coords(n_hi, self.diameter)
        clip_dist = self.softness * px_hi

        if self.ote_hi_cached is not None:
            ote_hi = lax.stop_gradient(self.ote_hi_cached).astype(coords_hi.dtype)
        else:
            ote_hi = self.ote.render_oversampled(
                coords_hi, clip_dist, ote_diameter=self.ote_diameter
            )
        par_hi = self.par.render_oversampled(coords_hi, clip_dist, ote_diameter=self.ote_diameter)
        combined = ote_hi * par_hi
        if oversample > 1:
            return dlu.downsample(combined, oversample, mean=True)
        return combined

    @eqx.filter_jit
    def calc_ote_mask(self, oversample=None) -> Array:
        """Render only the JWST OTE exit-pupil component at ``(npixels, npixels)``."""
        oversample = self.oversample if oversample is None else int(oversample)
        n_hi = self.npixels * oversample
        coords_hi = dlu.pixel_coords(n_hi, self.diameter)
        clip_dist = self.softness * (self.diameter / n_hi)
        ote_hi = self.ote.render_oversampled(coords_hi, clip_dist, ote_diameter=self.ote_diameter)
        return dlu.downsample(ote_hi, oversample, mean=True) if oversample > 1 else ote_hi

    @eqx.filter_jit
    def calc_par_mask(self, oversample=None) -> Array:
        """Render only the NIRISS CLEARP PAR component at ``(npixels, npixels)``."""
        oversample = self.oversample if oversample is None else int(oversample)
        n_hi = self.npixels * oversample
        coords_hi = dlu.pixel_coords(n_hi, self.diameter)
        clip_dist = self.softness * (self.diameter / n_hi)
        par_hi = self.par.render_oversampled(coords_hi, clip_dist, ote_diameter=self.ote_diameter)
        return dlu.downsample(par_hi, oversample, mean=True) if oversample > 1 else par_hi

    def sparse_apertures(self, npixels=None, diameter=None, oversample=None) -> Array:
        """Single-window ``(1, npixels, npixels)`` view for ``amigo.opd`` recipes."""
        return self.calc_mask(npixels=npixels, diameter=diameter, oversample=oversample)[None]

    def calc_transmission(self, npixels=None) -> Array:
        return self.calc_transmission_factor(npixels)

    def freeze_ote(self) -> "DynamicClearPupil":
        """Cache the oversampled OTE mask (float32, stop-gradient) while keeping PAR live.

        Allows per-visit ``PWCPOS`` PAR-only rotation without rotating the OTE, SMSS,
        ``wfs`` map, or NCPA layer, while cutting dynamic gradient memory by ~18x.
        """
        n_hi = self.npixels * self.oversample
        coords_hi = dlu.pixel_coords(n_hi, self.diameter)
        clip_dist = self.softness * (self.diameter / n_hi)
        ote_hi = self.ote.render_oversampled(coords_hi, clip_dist, ote_diameter=self.ote_diameter)
        cached = lax.stop_gradient(ote_hi.astype(np.float32))
        frozen = copy(self)
        object.__setattr__(frozen, "ote_hi_cached", cached)
        return frozen

    def to_static(self) -> "StaticClearPupil":
        """Freeze the rendered CLEARP transmission, keeping live OPD/amplitude state."""
        return StaticClearPupil(aperture=self)

    def __call__(self, wavefront):
        wavefront = wavefront * self.calc_transmission_factor(wavefront.npixels)
        wavefront = wavefront * self.calc_mask(wavefront.npixels, wavefront.diameter)
        wavefront = wavefront.add_opd(-self.calc_aberrations(wavefront.npixels))
        if self.normalise:
            return wavefront.normalise()
        return wavefront


class StaticClearPupil(BaseClearPupil, dl.TransmissiveLayer):
    """Frozen-transmission CLEARP pupil layer with live OPD and amplitude bases."""

    size: int = eqx.field(static=True)
    npixels: int = eqx.field(static=True)
    diameter: float = eqx.field(static=True)
    ote_diameter: float = eqx.field(static=True)
    pad_factor: float = eqx.field(static=True)
    ote_shift: tuple[float, float] = eqx.field(static=True)
    ote_rotation: float = eqx.field(static=True)

    def __init__(
        self, *, transmission=None, aperture: DynamicClearPupil | None = None, **geometry
    ):
        if aperture is not None and geometry:
            raise ValueError("Supply an aperture or geometry keywords, not both")

        pending_opds = geometry.pop("opds", None) if aperture is None else None
        pending_wfs = geometry.pop("wfs_opd", None) if aperture is None else None
        pending_alias = geometry.pop("alias", None) if pending_opds is not None else None
        sharing = geometry.pop("opd_sharing", None) if aperture is None else None
        fourier_modes = geometry.pop("fourier_modes", None)
        zernike_indices = geometry.pop("zernike_indices", DEFAULT_ZERNIKE_INDICES)
        include_segment_ptt = geometry.pop("include_segment_ptt", True)
        orthogonalise_ptt = geometry.pop("orthogonalise_ptt", False)
        include_ncpa = geometry.pop("include_ncpa", False)
        ncpa_zernikes = geometry.pop("ncpa_zernikes", tuple(range(11, 23)))
        ncpa_sharing = geometry.pop("ncpa_sharing", ())

        if aperture is None:
            aperture = DynamicClearPupil(**geometry)
        if transmission is None:
            transmission = aperture.calc_mask()
        transmission = np.asarray(transmission, dtype=float)
        if transmission.ndim == 3 and transmission.shape[0] == 1:
            transmission = transmission[0]
        if transmission.shape != (aperture.npixels, aperture.npixels):
            raise ValueError("transmission must have shape (npixels, npixels)")

        self.transmission = transmission
        self.normalise = aperture.normalise
        self.npixels = aperture.npixels
        self.size = aperture.npixels
        self.diameter = aperture.diameter
        self.ote_diameter = aperture.ote_diameter
        self.pad_factor = aperture.pad_factor
        ote_sh, ote_rot = _extract_ote_pose(aperture)
        self.ote_shift = (float(ote_sh[0]), float(ote_sh[1]))
        self.ote_rotation = float(ote_rot)
        for name in ("corners", "amp_basis", "amp_coeffs", "opds", "opd_sharing"):
            setattr(self, name, getattr(aperture, name))

        self.alias = {
            name: path
            for name, path in (aperture.alias or ())
            if path.split(".")[0] in {"opds", "amp_basis", "amp_coeffs"}
        }

        if pending_opds == "standard":
            built = clearp_standard_opds(
                self,
                fourier_modes=fourier_modes,
                zernike_indices=zernike_indices,
                include_segment_ptt=include_segment_ptt,
                orthogonalise_ptt=orthogonalise_ptt,
                wfs_opd=pending_wfs,
                include_ncpa=include_ncpa,
                ncpa_zernikes=ncpa_zernikes,
                ncpa_sharing=ncpa_sharing,
            )
            self.opds = built.opds
            self.alias = {**dict(built.alias or ()), **dict(pending_alias or ())}
            self.opd_sharing = built.opd_sharing
            if sharing is not None:
                merged = dict(self.opd_sharing or ())
                merged.update(
                    {
                        k: (v,) if isinstance(v, str) else tuple(v)
                        for k, v in sharing.items()
                    }
                )
                self.opd_sharing = tuple(merged.items())
        elif pending_opds is not None or pending_wfs is not None:
            if self.opds is not None:
                raise ValueError("Supply opds once, not on both aperture and StaticClearPupil")
            merged_opds = dict(pending_opds or ())
            if pending_wfs is not None:
                wfs_arr = np.asarray(pending_wfs, dtype=float)
                if wfs_arr.ndim == 2:
                    wfs_arr = wfs_arr[None]
                if wfs_arr.shape != (1, self.npixels, self.npixels):
                    raise ValueError(
                        "wfs_opd must have shape (npixels, npixels) or (1, npixels, npixels)"
                    )
                merged_opds = {"wfs": lax.stop_gradient(wfs_arr), **merged_opds}
            self.opds = merged_opds
            self.alias = {**dict(self.alias or ()), **dict(pending_alias or ())}
            self.opds, self.alias, self.opd_sharing = build_opds(self, sharing)
        elif sharing is not None:
            self.opds, self.alias, self.opd_sharing = build_opds(self, sharing)

    def sparse_apertures(self) -> Array:
        """Single-window ``(1, npixels, npixels)`` view for ``amigo.opd`` recipes."""
        return self.transmission[None]

    def calc_transmission(self) -> Array:
        return self.transmission * self.calc_transmission_factor(self.npixels)

    def __call__(self, wavefront):
        wavefront = wavefront * self.calc_transmission()
        wavefront = wavefront.add_opd(-self.calc_aberrations(wavefront.npixels))
        if self.normalise:
            return wavefront.normalise()
        return wavefront


def build_clearp_optics(pupil_mask=None, **kwargs):
    """Construct an ``AMIOptics`` instance inheriting ``pupil_mask``'s padded grid diameter."""
    from .optical_models import AMIOptics

    if pupil_mask is None:
        pupil_mask = StaticClearPupil(opds="standard")
    kwargs.setdefault("wf_npixels", pupil_mask.npixels)
    kwargs.setdefault("diameter", pupil_mask.diameter)
    return AMIOptics(pupil_mask=pupil_mask, **kwargs)
