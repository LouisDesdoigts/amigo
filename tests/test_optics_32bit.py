"""The optics and interp_ramp are float32-safe.

float32 gets the same pupil windows and resampling as float64, and every matrix product and
convolution asks XLA for full precision (its default on NVIDIA cards is TF32). The precision
check reads the lowered StableHLO, so it needs no GPU.
"""

import dLux.utils as dlu
import jax
import numpy as onp
import numpy.testing as npt
import pytest
from astropy.io import fits

jax.config.update("jax_enable_x64", True)

import jax.numpy as np  # noqa: E402

from amigo.core_models import AmigoModel  # noqa: E402
from amigo.detector_models import LinearDetector  # noqa: E402
from amigo.misc import interp, interp_ramp  # noqa: E402
from amigo.model_fits import PointFit, SplineVisFit  # noqa: E402
from amigo.opd import FourierOPD, FourierRecipe, PTTRecipe  # noqa: E402
from amigo.optical_models import AMIOptics, DynamicApertureMask, resample_intensity  # noqa: E402
from amigo.ramp_models import NonLinearRamp  # noqa: E402
from amigo.read_models import ReadModel  # noqa: E402

# The default windows (x, y), which the saved phase maps are sampled on. Two holes are on a
# half-pixel tie, which float32 used to round the other way.
WINDOWS = [[443, 818], [797, 409], [88, 613], [797, 204], [620, 101], [88, 204], [265, 101]]


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("amplitude_orders", [None, 1])  # calc_corners, then reduce_basis
def test_default_pupil_windows(x64, amplitude_orders):
    with jax.enable_x64(x64):
        mask = DynamicApertureMask(amplitude_orders=amplitude_orders)
        npt.assert_array_equal(mask.corners, WINDOWS)


# --- Focal-plane resampling --------------------------------------------------------------


@pytest.mark.parametrize("npixels,factor", [(240, 3), (81, 3), (240, 5), (64, 2)])
def test_resampling_grids_share_a_centre_in_float32(npixels, factor):
    from amigo.optical_models import resampling_grids

    with jax.enable_x64(False):
        knots, samples = (onp.asarray(g) for g in resampling_grids(npixels, factor))
    assert knots.dtype == samples.dtype == onp.float32
    for grid in (knots, samples):
        npt.assert_array_equal(grid, -grid[:, ::-1, ::-1])
    npt.assert_array_equal(onp.diff(knots[0, 0]), factor)
    npt.assert_array_equal(onp.diff(samples[0, 0]), 1)
    if factor % 2:  # the middle subpixel of each pixel sits exactly on its knot
        npt.assert_array_equal(samples[0, 0, factor // 2 :: factor], knots[0, 0])


def linspace_resample(image, factor):
    """The interpolation as it was: both grids from dlu.pixel_coords (linspace)."""
    n = image.shape[-1]
    return interp(image, dlu.pixel_coords(n, 2), dlu.pixel_coords(n * factor, 2), "cubic2")


def small_optics(psf_npixels=8, **kwargs):
    pupil = DynamicApertureMask(
        holes=np.array([[-1.0, -1.0], [1.0, 1.0]]),
        npixels=64,
        size=16,
        opds={"ptt": PTTRecipe(), "fourier": FourierRecipe(n_modes=3)},
    )
    return AMIOptics(
        pupil_mask=pupil,
        wf_npixels=64,
        filters=["F380M"],
        nwavels=1,
        psf_npixels=psf_npixels,
        fit_fourier=True,
        **kwargs,
    )


@pytest.mark.parametrize("interpolation", ["phasor", "intensity"])
def test_resampling_is_unchanged_in_float64(interpolation):
    # At the default 240 pixels. At a few other sizes (24, say) linspace round-off had put one
    # edge sample just outside the knots, where it was filled with zero.
    with jax.enable_x64(True):
        optics = small_optics(psf_npixels=80, psf_interpolation=interpolation)
        offset = np.array([2e-7, -1e-7])
        field = optics.propagate_mono(3.8e-6, offset, return_wf=True).phasor
        if interpolation == "phasor":
            power = sum(linspace_resample(x, 3) ** 2 for x in (field.real, field.imag))
            expected = dlu.downsample(power, 3, mean=True)
            npt.assert_array_equal(
                optics.propagate_mono(3.8e-6, offset), resample_intensity(field, 3)
            )
        else:
            intensity = dlu.downsample(linspace_resample(np.abs(field) ** 2, 3), 3, mean=True)
            expected = np.maximum(intensity, 0)
        result = optics.propagate_mono(3.8e-6, offset)
    npt.assert_allclose(result, expected, rtol=0, atol=1e-13 * float(expected.max()))


# --- Matrix products at full precision ---------------------------------------------------


def calslope_file():
    """A minimal calslope file with one bright pixel, enough to construct an exposure."""
    slopes = onp.zeros((2, 80, 80))
    slopes[:, 40, 46] = 1.0
    header = fits.Header(
        {
            "ROLL_REF": 10.0,
            "NINTS": 1,
            "FILTER": "F380M",
            "TARGPROP": "STAR",
            "OBSERVTN": "001",
            "PROGRAM": "01234",
            "ACT_ID": "02",
            "VISITGRP": "03",
            "EXPOSURE": "1",
            "IS_PSF": True,
            "FILENAME": "jw01234001001_03102_00001_nis_calslope.fits",
        }
    )
    hdus = [fits.PrimaryHDU(header=header)]
    for name, data in (
        ("SLOPE", slopes),
        ("SLOPE_COV", onp.ones((2, 2, 80, 80))),
        ("RAMP", onp.zeros((3, 80, 80))),
        ("RAMP_COV", onp.ones((3, 3, 80, 80))),
        ("SLOPE_SUP", onp.ones((80, 80), int)),
        ("BADPIX", onp.zeros((80, 80), int)),
    ):
        hdus.append(fits.ImageHDU(data, name=name))
    return fits.HDUList(hdus)


def build(fit, sparse, visibilities=False):
    """A small model and one exposure; call inside the precision it should have."""
    optics = small_optics(sparse=sparse, psf_interpolation="intensity")
    vis = optics.visibility_model("F380M", n_knots=5, n_modes=2) if visibilities else None
    exposure = fit(calslope_file())
    model = AmigoModel(
        exposures=[exposure],
        optics=optics,
        detector=LinearDetector(kernel_size=9, kernel_osamp=3),
        ramp_model=NonLinearRamp(time_steps=8, hidden_width=8, n_hidden_layers=2),
        read=ReadModel(),
        vis_model=vis,
    )
    return model, exposure


def low_precision_products(fn, *args):
    """(number of matrix products and convolutions, those not at full precision)."""
    text = jax.jit(fn).lower(*args).as_text()
    ops = [
        line.strip()
        for line in text.splitlines()
        if ("stablehlo.dot_general" in line or "stablehlo.convolution" in line)
        and ("xf32" in line or "complex<f32>" in line)
    ]
    full = lambda op: "precision = [HIGHEST, HIGHEST]" in op or op.count("precision HIGHEST") == 2
    return len(ops), [op for op in ops if not full(op)]


def assert_full_precision(fn, x):
    """Check fn's forward pass, forward-mode derivative and gradient."""
    tangent = jax.tree.map(np.ones_like, x)
    for traced in (
        fn,
        lambda x: jax.jvp(fn, (x,), (tangent,))[1],
        jax.grad(lambda x: sum(leaf.sum() for leaf in jax.tree.leaves(fn(x)))),
    ):
        count, low = low_precision_products(traced, x)
        assert count, "nothing to check: the trace has no matrix products"
        assert not low, f"{len(low)} of {count} not at full precision, e.g. {low[0][:300]}"


@pytest.mark.parametrize("sparse", [True, False])
def test_optics_matrix_products_are_full_precision(sparse):
    with jax.enable_x64(False):
        model, exposure = build(PointFit, sparse)

        def inputs(x):
            params, holes = x
            return model.set(["params", "optics.pupil_mask.holes.x"], [params, holes])

        x = (model.params, model.optics.pupil_mask.holes.x)
        assert x[1].dtype == onp.float32
        psf = exposure.model_psf(model)
        # each method alone, so none relies on another's protection
        assert_full_precision(lambda x: exposure.model_wfs(inputs(x)).phasor.real, x)
        assert_full_precision(lambda x: exposure.model_psf(inputs(x)).data, x)
        assert_full_precision(lambda x: exposure.model_illuminance(psf, inputs(x)).data, x)


def test_visibility_model_matrix_products_are_full_precision():
    with jax.enable_x64(False):
        model, exposure = build(SplineVisFit, sparse=True, visibilities=True)
        assert_full_precision(
            lambda params: exposure.model_psf(model.set("params", params)).data, model.params
        )


def test_interp_ramp_matrix_products_are_full_precision():
    with jax.enable_x64(False):
        ramp = np.linspace(0, 1, 9)[:, None, None] * np.ones((9, 6, 6))
        assert_full_precision(lambda ramp: interp_ramp(ramp, 5), ramp)


def test_fourier_kernels_are_full_precision():
    """load_opds builds these at start-up, outside any model method."""
    with jax.enable_x64(False):
        count, low = low_precision_products(lambda s: FourierOPD(3, 16).kx * s, np.float32(1))
    assert count and not low
