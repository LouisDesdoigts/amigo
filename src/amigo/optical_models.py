# import pkg_resources as pkg
from importlib import resources
from copy import copy
import equinox as eqx
import zodiax as zdx
from jax import Array, vmap, lax
import jax.numpy as np
import dLux as dl
import dLux.utils as dlu
from .misc import calc_throughput, interp, spectral_weights
from .intensity import Intensity
from .opd import (
    sum_opds,
    zernike_opd,
    build_opds,
    standard_opds,
    DEFAULT_ZERNIKE_INDICES,
    OPDCalibration,
    apply_opds,
    coefficient_value,
)
from jax.lax import dynamic_update_slice, dynamic_slice
from abcdLux import lct


def gen_powers(degree):
    """
    Generates the powers required for a 2d polynomial
    """
    n = dlu.triangular_number(degree)
    vals = np.arange(n)

    # Ypows
    tris = dlu.triangular_number(np.arange(degree))
    ydiffs = np.repeat(tris, np.arange(1, degree + 1))
    ypows = vals - ydiffs

    # Xpows
    tris = dlu.triangular_number(np.arange(1, degree + 1))
    xdiffs = np.repeat(n - np.flip(tris), np.arange(degree, 0, -1))
    xpows = np.flip(vals - xdiffs)

    return xpows, ypows


def distort_coords(coords, coeffs, pows):
    pow_base = np.multiply(*(coords[:, None, ...] ** pows[..., None, None]))
    distortion = np.sum(coeffs[..., None, None] * pow_base[None, ...], axis=1)
    return coords + distortion


def resampling_grids(npixels, factor):
    """(knots, samples) to interpolate an npixels image onto factor times as many pixels.

    Both are (2, n, n) coordinates in units of the fine pixel, built from exact integers and
    halves, so they share a centre in float32 as in float64. linspace (dlu.pixel_coords) offsets
    the two float32 grids by about 1e-5 pixel, which moves every star.
    """
    knots = (np.arange(npixels) - (npixels - 1) / 2) * factor
    samples = np.arange(npixels * factor) - (npixels * factor - 1) / 2
    return np.array(np.meshgrid(knots, knots)), np.array(np.meshgrid(samples, samples))


def resample_intensity(field, factor):
    """Interpolate a complex field, then average its subpixel intensities.

    The output keeps the input shape and pixel scale. Real and imaginary
    components are interpolated separately; no optical phase is reconstructed.
    """
    knots, samples = resampling_grids(field.shape[-1], factor)
    real = interp(field.real, knots, samples, "cubic2")
    imag = interp(field.imag, knots, samples, "cubic2")
    return dlu.downsample(real**2 + imag**2, factor, mean=True)


def get_noll_indices(radial_orders: Array | list = None, noll_indices: Array | list = None):
    if radial_orders is not None:
        radial_orders = np.array(radial_orders)

        if (radial_orders < 0).any():
            raise ValueError("Radial orders must be >= 0")

        noll_indices = []
        for order in radial_orders:
            start = dlu.triangular_number(order)
            stop = dlu.triangular_number(order + 1)
            noll_indices.append(np.arange(start, stop) + 1)
        noll_indices = np.concatenate(noll_indices)

    elif noll_indices is None:
        raise ValueError("Must specify either radial_orders or noll_indices")

    if noll_indices is not None:
        noll_indices = np.array(noll_indices, dtype=int)

    return noll_indices


def calc_mask(coords, f2f, pixel_scale):
    hex_fn = lambda coords: dlu.soft_reg_polygon(coords, f2f / np.sqrt(3), 6, pixel_scale)
    return vmap(hex_fn)(coords).sum(0)


def calc_basis(coords, f2f, radial_orders, polike=False):
    noll_inds = get_noll_indices(np.arange(radial_orders))

    if polike:
        basis_fn = lambda coords: dlu.polike_basis(6, noll_inds, coords, 2 * f2f / np.sqrt(3))
    else:
        basis_fn = lambda coords: dlu.zernike_basis(noll_inds, coords, 2 * f2f / np.sqrt(3))
    return vmap(basis_fn)(coords)


def get_initial_holes(diameter=6.603464, npixels=1024, x_shift=21, y_shift=-13):
    # file_path = pkg.resource_filename(__name__, "data/AMI_holes.npy")
    file_path = resources.files(__package__) / "data" / "AMI_holes.npy"
    shift = np.array([x_shift, y_shift]) * (diameter / npixels)
    return np.load(file_path) + shift[None, :]


def reduce_basis(basis, coords, holes, size=180):
    xs = coords[0, 0]
    npixels = len(xs)
    pixel_scale = np.diff(xs, axis=0).mean()

    # # Re-scale the coordinates to pixel units
    # arr_coords = coords / pixel_scale

    # Shift the coordinates to be centred at the corner (ie array indexed)
    cen_pix = npixels / 2
    if npixels % 2 == 0:
        cen_pix -= 0.5
    # arr_coords = arr_coords + (npixels / 2)

    # Get the holes positions in units of pixels
    holes_pix = nearest_pixel((holes / pixel_scale) + cen_pix)

    # Get the corners of the hole cut outs
    hole_corners = holes_pix - size // 2

    # Cut out the sections
    small_basis = np.zeros((*basis.shape[:2], size, size))

    # Note we do (j, i) here since the coordinates are (x, y) indexed
    for idx, (j, i) in enumerate(hole_corners):
        cut = basis[idx, :, i : i + size, j : j + size]
        small_basis = small_basis.at[idx, :].set(cut)
    return small_basis, hole_corners


# Fill in the full array
def expand(arr, index, npix):
    j, i = index
    empty = np.zeros((npix, npix))
    return dynamic_update_slice(empty, arr, (i, j))


def fill(arr, indices, npix):
    return vmap(expand, (0, 0, None))(arr, indices, npix).sum(0)


class BaseApertureMask(dl.OpticalLayer, zdx.Module):
    """AMIGO pupil coefficients retain their dLux 0.14 OPD sign convention.

    dLux 0.15 reverses the Fourier sign, so negate OPD when applying it to
    the complex field. The fitted coefficients and reference OPD stay unchanged.
    """

    opds: dict | None = eqx.field(default=None, kw_only=True)
    opd_sharing: tuple | None = eqx.field(default=None, kw_only=True, static=True)
    amp_basis: Array | None = eqx.field(default=None, kw_only=True)
    amp_coeffs: Array | None = eqx.field(default=None, kw_only=True)
    corners: Array

    def __init__(
        self,
        coords,
        holes,
        hole_coords,
        f2f,
        aberration_orders=None,
        amplitude_orders=None,
        polike=False,
        small_npix=180,
        opds=None,
    ):

        pixel_scale = np.diff(coords[0, 0]).mean()
        corners = calc_corners(holes, coords.shape[-1], pixel_scale * coords.shape[-1], small_npix)

        # The old radial-order input is a convenience builder, not a second
        # representation. Coefficients retain their existing nanometre units.
        if opds is not None and aberration_orders is not None:
            raise ValueError("Supply opds or aberration_orders, not both")
        self.opds = opds
        if aberration_orders is not None:
            local = np.stack([crop_windows(axis, corners, small_npix) for axis in coords], axis=1)
            local = local - holes[:, :, None, None]
            indices = get_noll_indices(np.arange(aberration_orders))
            zernikes = zernike_opd(
                local, indices, 2 * f2f / np.sqrt(3), per_hole=True, polike=polike
            )
            zernikes = zernikes.set("x", zdx.Map(x=zernikes.x, s=1e-9))
            self.opds = {"zernikes": zernikes}
            aliases = dict(self.alias or ())
            aliases.setdefault("aberrations", "opds.zernikes.x.x")
            self.alias = aliases

        # Calculate the amplitude basis functions
        if amplitude_orders is not None:
            amp_basis = calc_basis(hole_coords, f2f, amplitude_orders, polike)
            self.amp_basis, corners = reduce_basis(amp_basis, coords, holes, size=small_npix)
            self.amp_coeffs = np.zeros(self.amp_basis.shape[:-2])
        else:
            self.amp_basis = None
            self.amp_coeffs = None

        self.corners = corners

    def eval_basis(self, basis, coeffs, npixels=1024):
        small_eval = vmap(dlu.eval_basis)(basis, coeffs)
        return fill(small_eval, self.corners, npixels)

    def calc_transmission(self, npixels=1024):
        if self.amp_basis is not None:
            return 1 + self.eval_basis(self.amp_basis, self.amp_coeffs, npixels)
        return np.ones((npixels, npixels))

    @property
    def opd(self):
        """Total OPD in metres on the fixed (hole, row, column) windows."""
        return sum_opds(self.opds, (len(self.corners), self.size, self.size))

    def calc_aberrations(self, npixels=None):
        """Paste the total OPD stamps into a dense pupil for propagation."""
        npixels = self.npixels if npixels is None else npixels
        return fill(self.opd, self.corners, npixels)


class StaticApertureMask(BaseApertureMask, dl.TransmissiveLayer):
    size: int = eqx.field(static=True)
    npixels: int = eqx.field(static=True)
    diameter: float = eqx.field(static=True)

    def __init__(self, *, transmission=None, aperture=None, **geometry):
        """Freeze per-hole amplitude transmission on fixed pupil windows.

        Supply transmission as (holes, size, size) stamps or a full pupil image.
        Geometry keywords are the same as DynamicApertureMask. Alternatively,
        aperture supplies an existing dynamic mask at its current values.
        """
        if aperture is not None and geometry:
            raise ValueError("Supply an aperture or geometry keywords, not both")
        # Build recipes against the final static transmission, not an interim mask.
        pending_opds = geometry.pop("opds", None) if aperture is None else None
        pending_alias = geometry.pop("alias", None) if pending_opds is not None else None
        sharing = geometry.pop("opd_sharing", None) if aperture is None else None
        if aperture is None:
            geometry.setdefault("oversize", 1.1)  # Preserve the static OPD basis extent.
            aperture = DynamicApertureMask(**geometry)
        if transmission is None:
            transmission = aperture.sparse_apertures()
        transmission = np.asarray(transmission, float)
        stamps = (len(aperture.corners), aperture.size, aperture.size)
        full = (aperture.npixels, aperture.npixels)
        if transmission.shape not in (stamps, full):
            raise ValueError("Transmission must match the hole windows or full pupil")

        self.transmission = transmission
        self.normalise = aperture.normalise
        self.size = aperture.size
        # Freeze geometry only; preserve the existing amplitude and OPD state.
        for name in ("corners", "amp_basis", "amp_coeffs", "opds", "opd_sharing"):
            setattr(self, name, getattr(aperture, name))
        self.npixels = aperture.npixels
        self.diameter = aperture.diameter
        # Geometry is frozen; retain aliases to the live OPD/amplitude inputs.
        self.alias = {
            name: path
            for name, path in (aperture.alias or ())
            if path.split(".")[0] in {"opds", "amp_basis", "amp_coeffs"}
        }
        if pending_opds is not None:
            if self.opds is not None:
                raise ValueError("Supply opds or aberration_orders, not both")
            self.opds = pending_opds
            self.alias = {**dict(self.alias or ()), **dict(pending_alias or ())}
            self.opds, self.alias, self.opd_sharing = build_opds(self, sharing)
        elif sharing is not None:
            self.opds, self.alias, self.opd_sharing = build_opds(self, sharing)

    def calc_transmission(self):
        mask = self.transmission
        if mask.ndim == 3:
            mask = fill(mask, self.corners, self.npixels)
        return mask * super().calc_transmission(self.npixels)

    def sparse_fields(self, npixels, diameter):
        """
        Per-hole mask, OPD (metres), and amplitude-perturbation arrays -- each
        shape (n_holes, size, size) -- plus the physical (x, y) centre of
        each hole's local window. Sparse-propagation equivalent of
        `calc_transmission` + `calc_aberrations`, without ever assembling a
        dense (npixels, npixels) array.

        Transmission may be stored as hole stamps or a full pupil image.
        Full images are cropped on evaluation so restoring a calibrated
        transmission image also updates the sparse propagation path.
        """
        if npixels != self.npixels:
            raise ValueError("Aperture sampling must match its fixed pupil windows")
        mask = eqx.error_if(
            self.transmission,
            diameter != self.diameter,
            "Aperture diameter must match its fixed pupil windows",
        )
        if mask.ndim == 2:
            mask = crop_windows(mask, self.corners, self.size)

        opd = self.opd

        if self.amp_basis is not None:
            amp = vmap(dlu.eval_basis)(self.amp_basis, self.amp_coeffs)
        else:
            amp = np.zeros_like(mask)

        centers = window_centers(self.corners, self.size, npixels, diameter)
        return mask, opd, amp, centers

    def __call__(self, wavefront):
        wavefront *= self.calc_transmission()
        wavefront = wavefront.add_opd(-self.calc_aberrations(wavefront.npixels))
        if self.normalise:
            return wavefront.normalise()
        return wavefront


def nearest_pixel(position):
    """Index of the pixel nearest each position, with halves and near-halves rounding up.

    Two of the default holes lie on a half-pixel tie to within 1e-6 pixel. float64 puts them just
    above it, but float32 puts them exactly on it, where rint rounds to the even neighbour. That
    moves two pupil windows by a pixel while the saved phase maps do not move. The 1e-3 pixel
    margin is larger than float32 round-off here, so both precisions round up.
    """
    return np.floor(position + 0.5 + 1e-3).astype(int)


def calc_corners(holes, npixels, diameter, size):
    # Shift the coordinates to be centred at the corner (ie array indexed)
    cen_pix = npixels / 2
    if npixels % 2 == 0:
        cen_pix -= 0.5

    # Get the corners of the hole cut outs
    pixel_scale = diameter / npixels
    holes_pix = nearest_pixel((holes / pixel_scale) + cen_pix)
    corners = holes_pix - size // 2
    return corners


def crop_windows(arr, corners, size):
    """Crop the pupil windows using (x, y) corners and array (y, x) indexing."""
    return vmap(lambda corner: dynamic_slice(arr, (corner[1], corner[0]), (size, size)))(corners)


def window_centers(corners, size, npixels, diameter):
    """Physical (x, y) centres of the windows pasted into the full pupil."""
    return (corners + (size - npixels) / 2) * (diameter / npixels)


class PolynomialDistortion(zdx.Base):
    """Local per-hole coordinate distortions, without translation terms.

    Coordinates and coefficients are dimensionless. Zero coefficients give
    the identity map; order includes both linear and higher-order terms.
    """

    powers: Array
    coefficients: Array

    def __init__(self, order=3, n_holes=7, coefficients=None):
        if not isinstance(order, int) or order < 1:
            raise ValueError("Polynomial order must be a positive integer")
        self.powers = np.array(gen_powers(order + 1))[:, 1:]
        if coefficients is None:
            coefficients = np.zeros((n_holes, *self.powers.shape))
        coefficients = np.asarray(coefficients, float)
        if coefficients.ndim != 3 or coefficients.shape[1:] != self.powers.shape:
            raise ValueError("Coefficients must have shape (holes, 2, polynomial terms)")
        self.coefficients = coefficients

    def apply(self, coords):
        """Transform coordinates with shape (holes, 2, rows, columns)."""
        return vmap(distort_coords, (0, 0, None))(coords, self.coefficients, self.powers)


class AffineDistortion(PolynomialDistortion):
    """Four linear coefficients per hole; positions supply all translations."""

    def __init__(self, n_holes=7, coefficients=None):
        super().__init__(order=1, n_holes=n_holes, coefficients=coefficients)


def relative_positions(n_holes):
    """Orthonormal map from n-1 offsets to n zero-mean hole displacements.

    Apply the same map to x and y. No rotation or scale direction is removed.
    """
    row = np.arange(n_holes)[:, None]
    column = np.arange(1, n_holes)[None, :]
    values = np.where(row < column, 1, np.where(row == column, -column, 0))
    return values / np.sqrt(column * (column + 1))


class DynamicApertureMask(BaseApertureMask, dl.OpticalLayer):
    """Relative hole positions and local shapes inside fixed pupil windows.

    holes is a Zodiax Map from 2*(n_holes-1) fitted coordinates to physical
    positions in metres. The positions alias selects holes.x for fitting.
    distortion applies a local coordinate map; AffineDistortion is the default.
    Custom maps implement apply(coords) and should omit translations. f2f is
    the nominal hole size; local affine terms already allow size changes.
    """

    holes: zdx.Map
    distortion: zdx.Base
    f2f: Array
    normalise: bool
    size: int = eqx.field(static=True)
    npixels: int = eqx.field(static=True)
    diameter: float = eqx.field(static=True)
    oversample: int = eqx.field(static=True)

    def __init__(
        self,
        holes=None,
        f2f=0.80,
        diameter=6.603464,
        npixels=1024,
        positions=None,
        distortion=None,
        normalise=True,
        aberration_orders=None,
        amplitude_orders=None,
        oversize=1.2,
        polike=False,
        size=180,
        oversample=3,
        opds=None,
        alias=None,
        opd_sharing=None,
    ):
        if holes is None:
            holes = get_initial_holes(diameter, npixels)
        hole_map = holes if isinstance(holes, zdx.Map) else None
        holes = np.asarray(zdx.resolve(holes), float)
        if holes.ndim != 2 or holes.shape[1] != 2 or len(holes) < 2:
            raise ValueError("holes must resolve to shape (n_holes, 2), with at least two holes")
        if oversample < 1:
            raise ValueError("Oversampling must be positive")

        # Bind the reduced coordinates and nominal positions in one leaf.
        if hole_map is None:
            basis = np.einsum("hi,ab->ibha", relative_positions(len(holes)), np.eye(2))
            basis = basis.reshape(2 * (len(holes) - 1), len(holes), 2)
            hole_map = zdx.Map(x=np.zeros(basis.shape[0]), M=basis, b=holes)
        if positions is not None:
            positions = np.asarray(positions, float)
            if positions.shape != hole_map.x.shape:
                raise ValueError("positions must match the reduced coordinates in holes.x")
            hole_map = hole_map.set("x", positions)
        self.holes = hole_map
        self.alias = {"positions": "holes.x", **dict(alias or ())}
        self.distortion = (
            AffineDistortion(n_holes=len(holes)) if distortion is None else distortion
        )

        self.f2f = np.asarray(f2f, float)
        self.normalise = bool(normalise)
        self.size, self.npixels = size, npixels
        self.diameter, self.oversample = float(diameter), oversample

        # Build fixed windows and optional amplitude/OPD components.
        coords = dlu.pixel_coords(npixels, diameter)
        hole_coords = vmap(dlu.translate_coords, (None, 0))(coords, holes)
        super().__init__(
            coords=coords,
            holes=holes,
            hole_coords=hole_coords,
            f2f=f2f * oversize,
            aberration_orders=aberration_orders,
            amplitude_orders=amplitude_orders,
            polike=polike,
            small_npix=size,
            opds=opds,
        )
        if np.any(self.corners < 0) or np.any(self.corners + size > npixels):
            raise ValueError("Aperture windows extend outside the pupil")
        self.opds, self.alias, self.opd_sharing = build_opds(self, opd_sharing)

    def to_static(self):
        """Freeze the current geometry, retaining the same windows and OPD state."""
        return StaticApertureMask(aperture=self)

    def calc_mask(self, npixels=None, diameter=None, oversample=None):
        stamps = self.sparse_apertures(npixels, diameter, oversample)
        return fill(stamps, self.corners, self.npixels)

    def sparse_apertures(self, npixels=None, diameter=None, oversample=None):
        """Evaluate hole shapes on fixed windows, shifting masks within them."""
        if npixels is not None and npixels != self.npixels:
            raise ValueError("Aperture sampling must match its fixed pupil windows")
        oversample = self.oversample if oversample is None else oversample
        pixel_scale = np.asarray(self.diameter / self.npixels)
        if diameter is not None:
            pixel_scale = eqx.error_if(
                pixel_scale,
                diameter != self.diameter,
                "Aperture diameter must match its fixed pupil windows",
            )
        grid = dlu.pixel_coords(self.size * oversample, self.size * pixel_scale)
        centers = window_centers(self.corners, self.size, self.npixels, self.diameter)

        # Centre coordinates on each fitted hole; shape maps cannot translate it.
        local = grid[None] - (zdx.resolve(self.holes) - centers)[:, :, None, None]
        local = local / self.f2f
        warped = self.distortion.apply(local)

        # Integrate the softened hexagon over each pupil pixel.
        def render(coords):
            mask = dlu.soft_reg_polygon(coords, 1 / np.sqrt(3), 6, 0.25 * pixel_scale / self.f2f)
            return dlu.downsample(mask, oversample, mean=True)

        return vmap(render)(warped)

    def sparse_fields(self, npixels, diameter, oversample=None):
        """
        Per-hole mask, OPD (metres), and amplitude-perturbation arrays -- each
        shape (n_holes, size, size) -- plus the physical (x, y) centre of
        each hole's local window. This is the sparse-propagation equivalent
        of `calc_mask` + `calc_transmission` + `calc_aberrations`, without
        ever pasting per-hole content into a dense (npixels, npixels) array.
        """
        mask = self.sparse_apertures(npixels, diameter, oversample)

        opd = self.opd

        if self.amp_basis is not None:
            amp = vmap(dlu.eval_basis)(self.amp_basis, self.amp_coeffs)
        else:
            amp = np.zeros_like(mask)

        centers = window_centers(self.corners, self.size, npixels, diameter)
        return mask, opd, amp, centers

    def __call__(self, wavefront):
        wavefront *= self.calc_transmission(npixels=wavefront.npixels)
        wavefront *= self.calc_mask(wavefront.npixels, wavefront.diameter)
        wavefront = wavefront.add_opd(-self.calc_aberrations(wavefront.npixels))
        if self.normalise:
            return wavefront.normalise()
        return wavefront


class AMIOptics(dl.AngularOpticalSystem):
    """NIRISS optics using the retrain branch's ABCD dense/sparse propagators.

    ``defocus`` is the physical axial displacement in micrometres; it is not
    numerically interchangeable with the former angular-grid FFT parameter.
    ``sparse=True`` propagates the aperture windows separately, then adds their
    complex fields. The dense path is the default, matching retrain.

    By default construct Fourier (5 modes per axis), per-filter global Zernikes
    (Noll 5--10), and residual PTT. Only PTT is fitted by default. fit_fourier,
    fit_zernike, fit_ptt and fit_filter_ptt (the fixed per-filter PTT term of
    opd.add_filter_ptt) select fitted groups; false retains fixed values.
    opd_calibration accepts model.opd_calibration(), preserving reference geometry,
    basis arrays and coefficient mappings. No basis is rebuilt on this path.
    """

    filters: dict
    sparse: bool
    defocus: np.ndarray
    corners: np.ndarray
    psf_upsample: int
    psf_interpolation: str
    wavelength_batch_size: int = eqx.field(static=True)
    opd_coefficients: dict
    opd_fits: tuple = eqx.field(static=True)
    opds_applied: bool

    def __init__(
        self,
        nwavels=9,
        filters=["F380M", "F430M", "F480M"],
        radial_orders=None,
        aperture_distortion=None,
        amplitude_orders=4,
        oversample=3,
        psf_upsample=3,
        pupil_mask=None,
        normalise=True,
        psf_npixels=80,
        psf_pixel_scale=0.065524085,
        diameter=6.603464,
        wf_npixels=1024,
        f2f=0.80,
        oversize=1.2,
        defocus=0.01,
        polike=False,
        static=True,
        psf_interpolation="phasor",
        sparse=False,
        opds=None,
        opd_sharing=None,
        fourier_modes=None,
        zernike_indices=None,
        fourier_coeffs=None,
        zernike_coeffs=None,
        ptt_coeffs=None,
        fit_fourier=False,
        fit_zernike=False,
        fit_ptt=True,
        fit_filter_ptt=False,
        opd_calibration=None,
        wavelength_batch_size=1,
    ):
        # A calibration supplies the exact reference geometry and basis mappings.
        self.opd_coefficients = {}
        self.opds_applied = False
        if opd_calibration is not None:
            if not isinstance(opd_calibration, OPDCalibration):
                raise TypeError(
                    "opd_calibration must be an OPDCalibration from model.opd_calibration()"
                )
            if pupil_mask is not None or opds is not None or radial_orders is not None:
                raise ValueError("A calibrated OPD already supplies its reference aperture")
            if fourier_modes is not None or zernike_indices is not None:
                raise ValueError(
                    "A calibration retains its basis definitions; do not supply new modes"
                )
            pupil_mask = opd_calibration.aperture
            wf_npixels, diameter = pupil_mask.npixels, pupil_mask.diameter
            self.opd_coefficients = dict(opd_calibration.coefficients)

        self.sparse = bool(sparse)
        self.psf_upsample = psf_upsample
        if (
            isinstance(wavelength_batch_size, bool)
            or not isinstance(wavelength_batch_size, int)
            or wavelength_batch_size < 1
        ):
            raise ValueError("wavelength_batch_size must be a positive integer")
        self.wavelength_batch_size = wavelength_batch_size
        if psf_interpolation not in ("intensity", "phasor"):
            raise ValueError("psf_interpolation must be 'intensity' or 'phasor'")
        self.psf_interpolation = psf_interpolation
        self.defocus = np.array(defocus, float)
        self.filters = dict([(filt, calc_throughput(filt, nwavels=nwavels)) for filt in filters])

        layers = []

        layers += [("InvertY", dl.Flip(0))]

        if pupil_mask is not None and opds is not None:
            raise ValueError("Supply a pupil_mask or opds, not both")
        if pupil_mask is None:
            mask_type = StaticApertureMask if static else DynamicApertureMask
            pupil_mask = mask_type(
                distortion=aperture_distortion,
                diameter=diameter,
                npixels=wf_npixels,
                f2f=f2f,
                normalise=normalise,
                aberration_orders=radial_orders if opds is None else None,
                opds=opds,
                amplitude_orders=amplitude_orders,
                oversize=oversize,
                polike=polike,
            )
        if pupil_mask.opds is None:
            pupil_mask = standard_opds(
                pupil_mask,
                5 if fourier_modes is None else fourier_modes,
                DEFAULT_ZERNIKE_INDICES if zernike_indices is None else zernike_indices,
            )
        if opd_sharing is not None:
            sharing = dict(pupil_mask.opd_sharing or ())
            sharing.update(
                {
                    name: (fields,) if isinstance(fields, str) else tuple(fields)
                    for name, fields in opd_sharing.items()
                }
            )
            pupil_mask = copy(pupil_mask)
            object.__setattr__(pupil_mask, "opd_sharing", tuple(sharing.items()))

        # False means fixed, not absent. Keep all coefficients on the optics;
        # only selected groups become optimisation parameters in AmigoModel.
        flags = {
            "fourier_coeffs": fit_fourier,
            "zernike_coeffs": fit_zernike,
            "ptt_coeffs": fit_ptt,
            "filter_ptt_coeffs": fit_filter_ptt,
        }
        groups = dict(pupil_mask.opd_sharing or ())
        self.opd_fits = tuple(name for name in groups if flags.get(name, True))
        supplied = {
            "fourier_coeffs": fourier_coeffs,
            "zernike_coeffs": zernike_coeffs,
            "ptt_coeffs": ptt_coeffs,
        }
        for name, value in supplied.items():
            if value is not None:
                if name not in groups:
                    raise ValueError(f"No OPD component accepts {name!r}")
                self.opd_coefficients[name] = value
        # Validate supplied/calibrated values for the filters available here.
        for name, fields in groups.items():
            if all(field == "filter" for field in fields):
                for filt in filters:
                    coefficient_value(pupil_mask, name, self.opd_coefficients, {"filter": filt})
        # Apply values that need no exposure selection immediately.
        common = tuple(
            (name, fields)
            for name, fields in groups.items()
            if not fields or not isinstance(self.opd_coefficients.get(name), dict)
        )
        pupil_mask = apply_opds(pupil_mask, self.opd_coefficients, common, {})
        layers += [("pupil_mask", pupil_mask)]

        super().__init__(
            wf_npixels,
            diameter,
            layers,
            psf_npixels,
            np.asarray(psf_pixel_scale),
            oversample,
        )
        self.corners = pupil_mask.corners

    def for_filter(self, filt):
        """Select fixed OPD values for standalone propagation/visibility generation.

        Exposure-dependent values require ModelFit.update_optics instead. A
        wavelength array alone cannot identify which filter calibration to use.
        """
        if filt not in self.filters:
            raise ValueError(f"Unknown filter {filt!r}")
        aperture = apply_opds(
            self.pupil_mask,
            self.opd_coefficients,
            self.pupil_mask.opd_sharing or (),
            {"filter": filt},
        )
        return self.set(["pupil_mask", "opds_applied"], [aperture, True])

    def propagate_mono(self, wavelength, offset=np.zeros(2), return_wf=False):
        """
        Propagates a monochromatic point source through the optical layers.

        Parameters
        ----------
        wavelength : float, metres
            The wavelength of the wavefront to propagate through the optical layers.
        offset : Array, radians = np.zeros(2)
            The (x, y) offset from the optical axis of the source.
        return_wf: bool = False
            Return the propagated field before subpixel intensity averaging?

        Returns
        -------
        object : Array, Wavefront
            if `return_wf` is False, returns the psf Array.
            if `return_wf` is True, returns the field before intensity averaging.
        """
        if not self.opds_applied:
            groups = dict(self.pupil_mask.opd_sharing or ())
            if any(
                groups.get(name) and isinstance(value, dict) and value
                for name, value in self.opd_coefficients.items()
            ):
                raise ValueError(
                    "Select calibrated OPD with for_filter() or an exposure before propagation"
                )

        # Get pixel scale in radians
        pixel_scale = dlu.arcsec2rad(self.psf_pixel_scale / self.oversample)
        psf_npixels = self.psf_npixels * self.oversample

        # Getting the focal length from the pixel scale and pixel size.
        # NIRISS Pixel size quoted as 18 micron x 18 micron in JDOX
        pixel_scale_metres = 18e-6 / self.oversample
        focal_length = pixel_scale_metres / pixel_scale  # derived focal length

        # defining the propagator
        # defocus stored in microns, converted to metres in the propagator
        to_focal = dl.MFTPropagator(
            [
                ("ThinLens", dl.ABCDConjugatePlane(focal_length)),
                ("FreeSpace", dl.ABCDFreeSpace(+1e-6 * self.defocus)),
            ],
            dl.CoordSpec(n=psf_npixels, d=pixel_scale_metres),
        )

        if self.sparse:
            wf = self._propagate_pupil_sparse(wavelength, offset, to_focal)
        else:
            # Initialise wavefront
            wf = self.initialise_wavefront(wavelength, offset)

            # Apply layers
            for layer in list(self.layers.values()):
                wf = layer(wf)

            wf = to_focal(wf)

        # The propagator samples in metres; downstream detector/visibility
        # models use radians per pixel, as before the dLux upgrade.
        wf = wf.set("pixel_scale", pixel_scale)
        if return_wf:
            return wf
        if self.psf_interpolation == "intensity":
            # Retain the explicit legacy option for comparisons with saved fits.
            knots, samples = resampling_grids(wf.phasor.shape[-1], self.psf_upsample)
            intensity = interp(wf.psf, knots, samples, "cubic2")
            intensity = dlu.downsample(intensity, self.psf_upsample, mean=True)
            return np.where(intensity < 0, 0.0, intensity)
        return resample_intensity(wf.phasor, self.psf_upsample)

    def propagate(
        self,
        wavelengths,
        offset=None,
        weights=None,
        return_wf=False,
        return_psf=False,
        return_intensity=False,
    ):
        """Return a broadband array, PSF, spectral Intensity, or optical fields.

        Set at most one return flag. Fields precede subpixel intensity averaging;
        Intensity retains the wavelength axis for visibility modelling.
        wavelength_batch_size limits concurrent monochromatic propagations.
        """
        if sum((return_wf, return_psf, return_intensity)) > 1:
            raise ValueError("Set at most one of return_wf, return_psf, return_intensity")
        wavelengths = np.atleast_1d(wavelengths)
        weights = np.ones_like(wavelengths) / wavelengths.size if weights is None else weights
        weights = np.atleast_1d(weights)
        offset = np.zeros(2) if offset is None else np.asarray(offset)
        if weights.shape != wavelengths.shape:
            raise ValueError("Weights must have the same shape as wavelengths")
        if offset.shape != (2,):
            raise ValueError("Offset must have shape (2,) in radians")

        # Bound field-interpolation workspace without changing spectral sampling.
        # The wavelength axis and its final weighted sum retain their ordering.
        result = lax.map(
            lambda wavelength: self.propagate_mono(wavelength, offset, return_wf=return_wf),
            wavelengths,
            batch_size=self.wavelength_batch_size,
        )
        if return_wf:
            return result.multiply("phasor", np.sqrt(weights)[:, None, None])
        intensity = Intensity(
            result * weights[:, None, None],
            wavelengths,
            dlu.arcsec2rad(self.psf_pixel_scale / self.oversample),
        )
        if return_intensity:
            return intensity
        psf = intensity.to_psf()
        return psf if return_psf else psf.data

    def visibility_model(
        self,
        filt,
        *,
        n_knots,
        spectral_slope=None,
        pad=2,
        downsample=1,
        n_modes=None,
        retained_trace=0.99,
        batch_size=8,
        checkpoint=True,
    ):
        """Build a LogVisModel from this optics' centred, normalized-spectrum PSF.

        Uses the configured optical field, pixel scale and interpolation, with
        uniform image-pixel weighting and no source flux or detector response.
        ``n_knots`` is an odd UV grid size spanning twice the pupil diameter.
        ``spectral_slope=None`` uses throughput alone; otherwise apply the same
        linear spectral weighting as the forward fit.

        ``pad`` sets the FFT size factor for generation and later injection.
        ``downsample`` sums optical pixels for basis selection only. Choose
        ``n_modes`` explicitly or retain ``retained_trace`` of the JTJ spectrum.
        ``batch_size`` limits derivative columns per batch; ``checkpoint``
        trades recomputation for memory. The result stores complex modes,
        the full eigenvalue spectrum and sampling choices.
        """
        from .vis_models import LogVisModel, visibility_jtj, select_visibility_modes

        for name, value in (
            ("n_knots", n_knots),
            ("pad", pad),
            ("downsample", downsample),
            ("batch_size", batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if n_knots < 3 or n_knots % 2 == 0:
            raise ValueError("n_knots must be odd and at least three")
        if (self.psf_npixels * self.oversample) % downsample:
            raise ValueError("downsample must divide the optical intensity image size")
        if spectral_slope is not None:
            if np.ndim(spectral_slope) != 0 or not bool(np.isfinite(spectral_slope)):
                raise ValueError("spectral_slope must be a finite scalar")

        # Propagate the reference PSF using the forward model's spectral weights.
        wavelengths, throughput = self.filters[filt]
        weights = spectral_weights(throughput, spectral_slope)
        if not bool(np.all(np.isfinite(weights))):
            raise ValueError("spectral weights must have a finite, nonzero total")
        reference = self if self.opds_applied else self.for_filter(filt)
        intensity = reference.propagate(
            wavelengths,
            offset=np.zeros(2),
            weights=weights,
            return_intensity=True,
        )

        # Each independent complex knot has two real degrees of freedom.
        coords = dlu.pixel_coords(n_knots, 2 * self.diameter)
        identity = np.eye((n_knots**2 - 1) // 2, dtype=complex)
        knot_modes = np.concatenate([identity, 1j * identity])

        # Rank combinations of knots by their unweighted image response.
        jtj = visibility_jtj(
            intensity,
            knot_modes,
            coords,
            pad=pad,
            downsample=downsample,
            batch_size=batch_size,
            checkpoint=checkpoint,
        )
        modes, eigenvalues = select_visibility_modes(
            jtj,
            knot_modes,
            n_modes=n_modes,
            retained_trace=retained_trace,
        )
        return LogVisModel(
            {
                "otf_coords": coords,
                "modes": {filt: modes},
                "eigenvalues": {filt: eigenvalues},
                "fft_pad": pad,
                "basis_downsample": downsample,
            },
            filt,
        )

    def _propagate_pupil_sparse(self, wavelength, offset, to_focal):
        """
        Sparse-propagation equivalent of building the pupil-plane wavefront
        (`initialise_wavefront` + the `InvertY`/`pupil_mask` layers) and
        propagating it to the focal plane with `to_focal`. Instead of
        assembling a dense (wf_npixels, wf_npixels) pupil array, each hole's
        small local field is propagated individually and the results are
        coherently summed at the output.

        Parameters
        ----------
        wavelength : float, metres
        offset : Array, radians
            The (x, y) offset from the optical axis of the source.
        to_focal : dl.MFTPropagator
            The (uninvoked) focal-plane propagator, used only for its
            composed ABCD matrix and output coordinate specification -- this
            guarantees the sparse path uses exactly the same defocus/lens
            physics and output sampling as the dense path.

        Returns
        -------
        wf : dl.Wavefront
            The focal-plane wavefront, equivalent to `to_focal(wf)` in the
            dense path.
        """
        pupil_mask = self.layers["pupil_mask"]
        if not hasattr(pupil_mask, "sparse_fields"):
            raise NotImplementedError(
                f"Sparse propagation is not implemented for " f"{type(pupil_mask).__name__}."
            )

        ABCD = to_focal.abcd
        spec_out = to_focal.spec.xs

        # Per-hole mask, OPD, amplitude-perturbation, and window centres
        mask, opd, amp, centers = pupil_mask.sparse_fields(self.wf_npixels, self.diameter)

        # Per-hole local (x, y) coordinates, in the same frame as `centers`
        pixel_scale = self.diameter / self.wf_npixels
        local = dlu.nd_coords(pupil_mask.size, pixel_scale)
        x = centers[:, 0:1] + local[None, :]
        y = centers[:, 1:2] + local[None, :]

        # Entrance-pupil complex field per hole
        amplitude = mask * (1 + amp)
        phase = -dlu.opd2phase(opd, wavelength)

        # `InvertY` is applied to the wavefront before the pupil mask in the
        # dense path; on a flat tilted wavefront that only negates the
        # y-component of the source-offset tilt, so replicate that here
        # rather than flipping the already spatially-varying per-hole fields.
        tilt = (2 * np.pi / wavelength) * (offset[0] * x[:, None, :] - offset[1] * y[:, :, None])

        field = amplitude * np.exp(1j * (phase + tilt))
        if pupil_mask.normalise:
            field = field / np.sqrt(np.sum(np.abs(field) ** 2))
        else:
            # Match dLux's initial wavefront amplitude when normalization is off.
            field = field / self.wf_npixels**2

        prop_fn = vmap(
            lambda f, xi, yi: lct.lct_prop(
                u_in=f, spec_in=(xi, yi), spec_out=spec_out, lam=wavelength, ABCD=ABCD
            )
        )
        focal_field = prop_fn(field, x, y).sum(0)
        return dl.Wavefront.from_phasor(focal_field, wavelength, pixel_scale=to_focal.spec.d)
