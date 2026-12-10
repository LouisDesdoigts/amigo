"""The effective detector model (EDM) is float32-safe and unchanged in float64.

The reference functions below (``legacy_*`` and their helpers) are self-contained copies of
the EDM arithmetic before the float32 changes: polynomial distortion on the +-1/3 knots, the
box-overlap ``calc_kernels``, and the ramp built with the reset pedestal inside it and then
differenced. The tests check that the new code equals them in float64, and is much more
accurate than them in float32.
"""

import inspect
from collections import OrderedDict

import equinox as eqx
import interpax as ipx
import jax
import jax.numpy as np
import numpy as onp
import pytest
from jax import vmap
from jax.lax import dynamic_slice as dyn_slice, scan
import dLux.utils as dlu

jax.config.update("jax_enable_x64", True)

from amigo.discos import null_space  # noqa: E402
from amigo.optimisation import _cholesky  # noqa: E402
from amigo.ramp_models import NonLinearRamp, Ramp, calc_kernels  # noqa: E402
from amigo.read_models import PixelNonLinearity, ReadModel  # noqa: E402

NPIX = 80
PEDESTAL_DN = 12.5e3
GAIN = 1.61


# --- Reference: the EDM arithmetic before the float32 changes (frozen copies) --------------


def legacy_interp_ramp(ramp, ngroups):
    ts = np.linspace(0, 1, len(ramp))
    groups = (np.arange(ngroups) + 1) / ngroups
    interpolator = eqx.filter_vmap(
        lambda f: ipx.interp1d(groups, ts, f, method="cubic2", extrap=True),
        in_axes=1,
        out_axes=1,
    )
    ramp_vec = ramp.reshape(len(ramp), -1)
    return interpolator(ramp_vec).reshape(ngroups, *ramp.shape[1:])


def legacy_distort_coords(coords, coeffs, pows):
    pow_base = np.multiply(*(coords[:, None, ...] ** pows[..., None, None]))
    distortion = np.sum(coeffs[..., None, None] * pow_base[None, ...], axis=1)
    return coords + distortion


def legacy_to_edges(box):
    return np.array(
        [
            [box[0] - box[-1] / 2, box[0] + box[-1] / 2],
            [box[1] - box[-1] / 2, box[1] + box[-1] / 2],
        ]
    )


def legacy_calc_overlap(small, large):
    return np.maximum(0.0, np.minimum(small[1], large[1]) - np.maximum(small[0], large[0]))


def legacy_overlap_fn(cen, size=1 / 3):
    large_box = np.array([0.0, 0.0, 1.0])
    small_box = np.array([cen[0], cen[1], size])
    small_edges = legacy_to_edges(small_box)
    large_edges = legacy_to_edges(large_box)
    overlap_x = legacy_calc_overlap(small_edges[0], large_edges[0])
    overlap_y = legacy_calc_overlap(small_edges[1], large_edges[1])
    return overlap_x * overlap_y / small_box[-1] ** 2


def legacy_fill_array(outer, inner):
    n = (len(outer) - len(inner)) // 2
    return outer.at[n:-n, n:-n].set(inner)


def legacy_array_to_kernels(array, npix, k_size):
    reshaped = array.reshape(npix, k_size, npix, k_size)
    return np.transpose(reshaped, (1, 3, 0, 2))


def legacy_kernels_to_array(kernels):
    k_size, _, npix, _ = kernels.shape
    permuted = np.transpose(kernels, (2, 0, 3, 1))
    return permuted.reshape(npix * k_size, npix * k_size)


def legacy_apply_kernels_stride(illuminance, kernels, stride=3):
    shape = kernels.shape
    ksize, npix = shape[0], shape[-1]
    k = ksize // stride
    illum = np.pad(illuminance, ((k, k), (k, k)), mode="constant")
    kernels_vec = kernels.reshape(ksize, ksize, -1)

    def conv_fn(i, j, kernel):
        return np.sum(dyn_slice(illum, (i, j), (ksize, ksize)) * kernel)

    indices = stride * np.indices((npix, npix)).reshape(2, -1)
    convd_vec = vmap(conv_fn, (-1, -1, -1))(*indices, kernels_vec)
    return convd_vec.reshape(shape[2:])


def legacy_calc_kernels(coords):
    shape = coords.shape
    oversample, npix = shape[1], shape[-1]
    full_coords = vmap(legacy_kernels_to_array)(coords)
    empty_coords = np.tile(dlu.pixel_coords(3, 1), (npix + 2, npix + 2))
    padded = vmap(legacy_fill_array)(empty_coords, full_coords)
    k_size = 3
    n = k_size * oversample
    rel_cen = dlu.pixel_coords(3, 3)

    def kern_fn(i, j):
        coords_window = dyn_slice(padded, (0, i, j), (2, n, n))
        coords_kerns = vmap(legacy_array_to_kernels, (0, None, None))(coords_window, 3, k_size)
        box_coord_kerns = coords_kerns + rel_cen[:, None, None, ...]
        box_coords = vmap(legacy_kernels_to_array)(box_coord_kerns)
        box_coords_vec = box_coords.reshape(2, -1).T
        return vmap(legacy_overlap_fn)(box_coords_vec).reshape(n, n)

    indices = k_size * np.indices((npix, npix)).reshape(2, -1)
    kernels_vec = vmap(kern_fn, out_axes=-1)(*indices)
    return kernels_vec.reshape(n, n, npix, npix)


def legacy_kernels(kernel_model, charge):
    spatial_features = kernel_model.spatial_encoder(charge)
    coeffs = kernel_model.bleed_encoder(spatial_features)
    coeffs_vec = coeffs.reshape(len(coeffs), -1)
    distort_fn = lambda c: legacy_distort_coords(
        kernel_model.knots, c.reshape(kernel_model.powers.shape), kernel_model.powers
    )
    coords = vmap(distort_fn, -1, -1)(coeffs_vec).reshape(2, 3, 3, *charge.shape)
    return legacy_calc_kernels(coords)


def legacy_evolve_illuminance(ramp_model, illuminance, charge, ngroups):
    illuminance = illuminance / ramp_model.norm / ramp_model.time_steps
    charge = charge / ramp_model.norm
    sensitivity = ramp_model.ff_model.sensitivity

    def step(charge, _):
        kernels = legacy_kernels(ramp_model.kernel_model, charge)
        new_charge = charge + legacy_apply_kernels_stride(illuminance, kernels)
        return new_charge, new_charge

    _, steps = scan(step, charge, xs=None, length=ramp_model.time_steps)
    charges = np.concatenate([charge[None], steps], axis=0)
    charges = charges * dlu.downsample(sensitivity, 3)
    return ramp_model.norm * legacy_interp_ramp(charges, ngroups)


def legacy_slopes(ramp_model, read_model, illuminance, charge, ngroups):
    ramp = legacy_evolve_illuminance(ramp_model, illuminance, charge, ngroups)
    return np.diff(read_model(Ramp(ramp, 1.0)), axis=0)


# --- Fixtures --------------------------------------------------------------------------------


def to_dtype(tree, dtype):
    """Cast every floating-point array leaf of tree to dtype."""

    def cast(x):
        if isinstance(x, (jax.Array, onp.ndarray)) and np.issubdtype(x.dtype, np.floating):
            return np.asarray(x, dtype)
        return x

    return jax.tree.map(cast, tree)


def make_scene(ngroups, seed=0):
    """A bright off-centre PSF on a ~12.5 kDN reset pedestal, with generic (non-trivial)
    flat field, non-linearity, dark current, IPC and 1/f terms. The peak pixel collects
    ~2e4 e- over the ramp, below full well."""
    rng = onp.random.default_rng(seed)
    ramp_model = NonLinearRamp(SRF=0.0)
    weights = ramp_model.nn_weights
    weights = weights * (1 + 0.3 * rng.standard_normal(weights.shape))
    ramp_model = ramp_model.set(
        ["nn_weights", "FF"],
        [np.asarray(weights), np.asarray(1 + 0.02 * rng.standard_normal((NPIX, NPIX)))],
    )

    one_on_fs = 0.5 * rng.standard_normal((ngroups, NPIX, 2))
    read_model = ReadModel(dark_current=0.44, one_on_fs=one_on_fs, gain=GAIN)
    non_lin = -0.06 + 0.02 * rng.standard_normal((1, NPIX, NPIX))
    read_model = read_model.set("non_linearity", np.asarray(non_lin))

    # Illuminance on the 3x oversampled grid
    x = (np.arange(3 * NPIX) - 3 * NPIX / 2 + 2.3) / 3
    r2 = x[None, :] ** 2 + (x[:, None] - 1.7) ** 2
    illuminance = 2e4 / 9 * np.exp(-r2 / (2 * 1.3**2)) + 2.0

    bias = GAIN * (PEDESTAL_DN + 300 * rng.standard_normal((NPIX, NPIX)))
    return ramp_model, read_model, illuminance, np.asarray(bias)


def new_slopes(ramp_model, read_model, illuminance, charge, ngroups):
    pedestal, increments = ramp_model.evolve_illuminance_split(illuminance, charge, ngroups)
    return read_model.read_slopes(pedestal, increments)


def full_ramp_slopes(read_model, pedestal, increments):
    return np.diff(read_model(Ramp(pedestal[None] + increments, 1.0)), axis=0)


def pedestal_floor(ramp):
    """Absolute float64 floor of any route that differences the full ramp."""
    return 32 * onp.finfo(onp.float64).eps * float(np.abs(ramp).max())


def rel_rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b**2)))


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# --- Float64: unchanged ----------------------------------------------------------------------


def test_float64_matches_legacy():
    """In float64 the new kernels, ramp and slopes equal the legacy ones to rounding."""
    ngroups = 6
    ramp_model, read_model, illuminance, bias = make_scene(ngroups)

    charge = bias / ramp_model.norm
    new_k = ramp_model.kernel_model(charge)
    old_k = legacy_kernels(ramp_model.kernel_model, charge)
    assert float(np.abs(old_k - 1).max()) > 1e-3  # the kernels are not trivial
    onp.testing.assert_allclose(new_k, old_k, rtol=0, atol=1e-13)

    old_ramp = legacy_evolve_illuminance(ramp_model, illuminance, bias, ngroups)
    new_ramp = ramp_model.evolve_illuminance(illuminance, bias, ngroups)
    onp.testing.assert_allclose(new_ramp, old_ramp, rtol=1e-13)

    old = legacy_slopes(ramp_model, read_model, illuminance, bias, ngroups)
    new = new_slopes(ramp_model, read_model, illuminance, bias, ngroups)
    # The legacy slopes are themselves only good to ~eps * pedestal, the cancellation this
    # change removes, so a pure relative tolerance is wrong for faint pixels.
    onp.testing.assert_allclose(new, old, rtol=1e-13, atol=pedestal_floor(old_ramp))


@pytest.mark.parametrize("bleed, use_charge", [(True, True), (False, True), (False, False)])
def test_read_slopes_equals_differenced_ramp(bleed, use_charge):
    """return_slopes=True and np.diff of return_slopes=False agree, with and without bleed
    and pedestal."""
    ngroups = 5
    ramp_model, read_model, illuminance, bias = make_scene(ngroups)
    ramp_model = ramp_model.set(["bleed", "use_charge"], [bleed, use_charge])
    pedestal, increments = ramp_model.evolve_illuminance_split(illuminance, bias, ngroups)
    full = ramp_model.evolve_illuminance(illuminance, bias, ngroups)
    onp.testing.assert_array_equal(full, pedestal[None] + increments)
    old = np.diff(read_model(Ramp(full, 1.0)), axis=0)
    new = read_model.read_slopes(pedestal, increments)
    onp.testing.assert_allclose(new, old, rtol=1e-13, atol=pedestal_floor(full))


def test_read_slopes_any_layer_order_and_cubic_non_linearity():
    """IPC before a cubic non-linearity (the pipeline-branch order), per-pixel dark."""
    ngroups = 7
    rng = onp.random.default_rng(3)
    _, _, illuminance, bias = make_scene(ngroups)
    rm = ReadModel(
        dark_current=0.44 + 0.05 * rng.random((NPIX, NPIX)),
        per_pixel_dark=True,
        one_on_fs=0.5 * rng.standard_normal((ngroups, NPIX, 2)),
        gain=GAIN,
    )
    nl = PixelNonLinearity(gain=GAIN, poly_order=3)
    coeffs = np.asarray(
        [
            0.02 + 0.01 * rng.standard_normal((NPIX, NPIX)),
            -0.06 + 0.02 * rng.random((NPIX, NPIX)),
        ]
    )
    nl = eqx.tree_at(lambda layer: layer.non_linearity, nl, coeffs)
    layers = OrderedDict(
        [
            ("read", rm.layers["read"]),
            ("IPC", rm.layers["IPC"]),
            ("pixel_non_linearity", nl),
            ("amplifier", rm.layers["amplifier"]),
        ]
    )
    rm = eqx.tree_at(lambda r: r.layers, rm, layers)

    pedestal = bias
    step = dlu.downsample(illuminance, 3, mean=False) / ngroups
    increments = np.cumsum(np.broadcast_to(step, (ngroups, NPIX, NPIX)), axis=0)
    old = full_ramp_slopes(rm, pedestal, increments)
    new = rm.read_slopes(pedestal, increments)
    onp.testing.assert_allclose(new, old, rtol=1e-13, atol=pedestal_floor(pedestal + increments))


@pytest.mark.skipif(
    "dark_transient_pairs" not in inspect.signature(ReadModel.__init__).parameters,
    reason="no dark transient on this branch",
)
def test_read_slopes_with_dark_transient():
    ngroups = 8
    rng = onp.random.default_rng(4)
    one_on_fs = 0.5 * rng.standard_normal((ngroups, NPIX, 2))
    rm = ReadModel(dark_transient_pairs=3, one_on_fs=one_on_fs)
    transient = rm.layers["read"].dark_transient
    rm = eqx.tree_at(
        lambda r: r.layers["read"].dark_transient,
        rm,
        np.asarray(rng.standard_normal(np.shape(transient))),
    )
    rm = rm.set("non_linearity", np.asarray(-0.06 + 0.02 * rng.random((1, NPIX, NPIX))))
    pedestal = GAIN * (PEDESTAL_DN + 300 * rng.standard_normal((NPIX, NPIX)))
    increments = np.cumsum(50 * rng.random((ngroups, NPIX, NPIX)), axis=0)
    old = full_ramp_slopes(rm, pedestal, increments)
    new = rm.read_slopes(pedestal, increments)
    onp.testing.assert_allclose(new, old, rtol=1e-13, atol=pedestal_floor(pedestal + increments))


def test_matmul_precision_context_is_noop_on_cpu():
    """predict_deltas runs under default_matmul_precision('highest'); on CPU that must not
    change a single bit."""
    if jax.default_backend() != "cpu":
        pytest.skip("CPU-only check")
    ramp_model, _, _, bias = make_scene(2)
    km = ramp_model.kernel_model
    charge = bias / ramp_model.norm
    deltas = km.predict_deltas(charge)

    coeffs = km.bleed_encoder(km.spatial_encoder(charge))
    xpows, ypows = km.powers
    knots = np.round(3 * km.knots)
    base = knots[0][None] ** xpows[:, None, None]
    base *= knots[1][None] ** ypows[:, None, None]
    coeffs = coeffs.reshape(*km.powers.shape, *charge.shape)
    coeffs = coeffs * (3.0 ** (1 - xpows - ypows))[None, :, None, None]
    onp.testing.assert_array_equal(deltas, np.einsum("abij,bxy->axyij", coeffs, base))


# --- Float32: accurate -----------------------------------------------------------------------


def test_float32_zero_shift_conserves_charge_exactly():
    with jax.enable_x64(False):
        deltas = np.zeros((2, 3, 3, NPIX, NPIX), np.float32)
        kernels = calc_kernels(deltas)
        assert kernels.dtype == np.float32
        inner = kernels[3:6, 3:6, 5:-5, 5:-5].sum(axis=(0, 1))
        total = kernels[:, :, 5:-5, 5:-5].sum(axis=(0, 1))
        onp.testing.assert_array_equal(inner, 9.0)
        onp.testing.assert_array_equal(total - inner, 0.0)


@pytest.mark.parametrize("shift", [1e-8, 1e-6, 1e-4, 1e-2, 1e-1])
def test_float32_small_shift_values_and_gradients(shift):
    """A uniform x shift of one pixel's subpixels: kernel values and their derivative in
    float32 match float64 (the derivative is exactly -1 on the three right-edge subpixels)."""

    def bleed(delta, dtype):
        deltas = np.zeros((2, 3, 3, 4, 4), dtype).at[0, :, :, 1, 1].set(delta)
        return calc_kernels(deltas)[:, :, 1, 1]

    with jax.enable_x64(False):
        k32 = bleed(np.float32(shift), np.float32)
        g32 = jax.jacfwd(lambda d: bleed(d, np.float32))(np.float32(shift))
    k64 = bleed(np.float64(shift), np.float64)
    h = 1e-3 * shift
    g64 = (bleed(shift + h, np.float64) - bleed(shift - h, np.float64)) / (2 * h)

    onp.testing.assert_allclose(k32, k64, rtol=2e-6, atol=2e-6 * shift)
    onp.testing.assert_allclose(g32, g64, rtol=2e-6, atol=1e-9)
    assert float(np.abs(g64).sum()) == pytest.approx(3.0)


def test_float32_slopes_immune_to_pedestal():
    """64-group ramp on a 12.5 kDN pedestal: float32 slopes match float64 to < 2e-4 DN and
    < 5e-6 relative RMS, and differencing the full ramp (the legacy route) is > 10x worse."""
    ngroups = 64
    ramp_model, read_model, illuminance, bias = make_scene(ngroups)
    ref = new_slopes(ramp_model, read_model, illuminance, bias, ngroups)

    with jax.enable_x64(False):
        args32 = to_dtype((ramp_model, read_model, illuminance, bias), np.float32)
        s32 = new_slopes(*args32, ngroups)
        ramp32 = args32[0].evolve_illuminance(*args32[2:], ngroups)
        old32 = np.diff(args32[1](Ramp(ramp32, 1.0)), axis=0)
    assert s32.dtype == np.float32

    assert rms(s32, ref) < 2e-4, rms(s32, ref)
    assert rel_rms(s32, ref) < 5e-6, rel_rms(s32, ref)
    assert rms(old32, ref) > 10 * rms(s32, ref), (rms(old32, ref), rms(s32, ref))


def test_float32_flux_derivative():
    """d(slopes)/d(flux scale) in float32 matches float64 to < 5e-6 relative RMS."""
    ngroups = 13
    ramp_model, read_model, illuminance, bias = make_scene(ngroups)

    def tangent(ramp_model, read_model, illuminance, bias, one):
        fn = lambda s: new_slopes(ramp_model, read_model, s * illuminance, bias, ngroups)
        return jax.jvp(fn, (one,), (one,))[1]

    ref = tangent(ramp_model, read_model, illuminance, bias, np.float64(1))
    with jax.enable_x64(False):
        args32 = to_dtype((ramp_model, read_model, illuminance, bias), np.float32)
        t32 = tangent(*args32, np.float32(1))
    assert t32.dtype == np.float32
    assert rel_rms(t32, ref) < 5e-6, rel_rms(t32, ref)


# --- Float32: downstream tolerances ----------------------------------------------------------


def test_null_space_rank_in_float32():
    """A float32 response of rank 20 in 26 columns has rank 20 (1e-12 would report 26)."""
    rng = onp.random.default_rng(5)
    response = rng.standard_normal((300, 20)) @ rng.standard_normal((20, 26))
    assert null_space(np.asarray(response))[1]["rank"] == 20
    with jax.enable_x64(False):
        assert null_space(np.asarray(response, np.float32))[1]["rank"] == 20


def test_cholesky_symmetry_gate():
    rng = onp.random.default_rng(6)
    a = rng.standard_normal((4, 4))
    cov = onp.broadcast_to(a @ a.T + 4 * onp.eye(4), (3, 4, 4)).copy()
    data = onp.zeros((3, 4))

    cov32 = cov.astype(onp.float32)
    cov32[0, 0, 1] = onp.nextafter(cov32[0, 0, 1], onp.float32(onp.inf))
    with jax.enable_x64(False):
        _cholesky(np.asarray(data, np.float32), np.asarray(cov32))  # one ulp: accepted

    cov64 = cov.copy()
    cov64[0, 0, 1] *= 1 + 1e-8
    with pytest.raises(ValueError, match="not symmetric"):
        _cholesky(np.asarray(data), np.asarray(cov64))
