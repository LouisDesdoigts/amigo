import jax
import equinox as eqx
import zodiax as zdx
import jax.numpy as np
import jax.nn as nn
import jax.random as jr
import jax.tree as jtu
import dLux as dl
import dLux.utils as dlu
from jax import vmap
from jax.lax import dynamic_slice as dyn_slice, scan
from .optical_models import gen_powers
from .core_models import NNWrapper
from .misc import interp_ramp


class Ramp(dl.PSF):
    pass


def model_ramp(psf, ngroups):
    """Applies an 'up the ramp' model of the input 'optical' PSF. Input PSF.data
    should have shape (npix, npix) and return shape (ngroups, npix, npix)"""
    lin_ramp = (np.arange(ngroups) + 1) / ngroups
    return psf[None, ...] * lin_ramp[..., None, None]


def quadratic_SRF(a, oversample, norm=True):
    """
    norm will normalise the SRF to have a mean of 1
    """
    coords = dlu.pixel_coords(oversample, 2)
    # quad = 1 - np.sum((a * coords) ** 2, axis=0)
    # quad = 1 - a * np.sum(coords**2, axis=0)
    quad = 1 - a * np.hypot(*coords)
    if norm:
        quad -= quad.mean() - 1
    return quad


def broadcast_subpixel(pixels, subpixel):
    npix = pixels.shape[1]
    oversample = subpixel.shape[0]
    bc_sens_map = subpixel[None, :, None, :] * pixels[:, None, :, None]
    return bc_sens_map.reshape((npix * oversample, npix * oversample))


class PixelSensitivity(zdx.Base):
    FF: jax.Array
    SRF: jax.Array
    use_SRF: bool

    def __init__(self, FF=np.ones((80, 80)), SRF=0.0, use_SRF=False):
        self.FF = np.array(FF, float)
        self.SRF = np.array(SRF, float)
        """
        The SRF curve is not real and cant hurt us to <<1%. Throw it in the bin
        – Louis Desdoigts, Feb 11th 2026
        """
        self.use_SRF = use_SRF

    @property
    def sensitivity(self):
        """Return the oversampled (240, 240) pixel sensitivities"""
        if self.use_SRF:
            return broadcast_subpixel(self.FF, quadratic_SRF(self.SRF, 3))
        else:
            return broadcast_subpixel(self.FF, np.ones((3, 3)))


# def overlap_fraction(large_box, small_box):
#     # Compute the edges of the small and large squares.
#     small_edges = to_edges(small_box)
#     large_edges = to_edges(large_box)

#     # Compute the overlapping length in the x and y directions.
#     overlap_x = calc_overlap(small_edges[0], large_edges[0])
#     overlap_y = calc_overlap(small_edges[1], large_edges[1])

#     # Calculate the overlapping area and return the fraction relative to the small square's area.
#     overlap_area = overlap_x * overlap_y
#     small_area = small_box[-1] ** 2
#     return overlap_area / small_area


# def kernels_to_array(oversampled_array):
#     npix, _, n, _ = oversampled_array.shape
#     return oversampled_array.transpose(0, 2, 1, 3).reshape(npix * n, npix * n)


# def array_to_kernels(full_res_array, npix, n):
#     return full_res_array.reshape(npix, n, npix, n).transpose(0, 2, 1, 3)


# def calc_kernels(coords):
#     # coords shape: (npix, npix, 2, k_size, k_szie)
#     shape = coords.shape
#     npix, oversample = shape[0], shape[-1]

#     #
#     full_coords = vmap(kernels_to_array, 2)(coords)  # (n*npix, n*npix)

#     # Create an empty coordinates array to pad
#     empty_coords = np.tile(dlu.pixel_coords(3, 1), (npix + 2, npix + 2))
#     padded = vmap(fill_array)(empty_coords, full_coords)

#     # Define the convolution function
#     k_size = 3  # Hard set the kernel size for now
#     n = k_size * oversample

#     # cens = dlu.pixel_coords(npix + 1, npix + 1)
#     rel_cen = dlu.pixel_coords(3, 3)
#     # ones = np.ones((3, 3, 2))
#     # rel_cen_kerns = ones[..., None, None] * rel_cen[None, None, ...]
#     # rel_cen_im = vmap(kernels_to_array, 2)(rel_cen_kerns)

#     def kern_fn(i, j):
#         # Get the grid of neighbouring coordinates
#         coords_window = dyn_slice(padded, (0, i, j), (2, n, n))
#         coords_kerns = vmap(array_to_kernels, (0, None, None))(coords_window, 3, k_size)
#         box_coord_kerns = coords_kerns + rel_cen[..., None, None]

#         box_coords = vmap(kernels_to_array)(box_coord_kerns)
#         box_coords_vec = box_coords.reshape(2, -1).T
#         fractions = vmap(overlap_fn)(box_coords_vec)
#         return fractions.reshape(n, n)

#     # Apply the convolution
#     indices = k_size * np.indices((npix, npix)).reshape(2, -1)
#     return vmap(kern_fn)(*indices).reshape(npix, npix, n, n)


def apply_kernels_stride(illuminance, kernels, stride=3):
    """
    Convolves the Illuminance with the kernels.

    Kernels should have shape (k, k, 80, 80)
    Illuminance should have shape (240, 240)
    Their size ratio should be stride
    k needs to at least the oversample factor
    """
    shape = kernels.shape
    ksize, npix = shape[0], shape[-1]
    k = ksize // stride

    # Assume illuminance has shape (npix, npix)
    padding = ((k, k), (k, k))
    illum = np.pad(illuminance, padding, mode="constant")

    # Get the kernel vector
    kernels_vec = kernels.reshape(ksize, ksize, -1)

    # Define the convolution function
    def conv_fn(i, j, kernel):
        return np.sum(dyn_slice(illum, (i, j), (ksize, ksize)) * kernel)

    # Apply the convolution
    indices = stride * np.indices((npix, npix)).reshape(2, -1)
    # print(indices.shape)

    convd_vec = vmap(conv_fn, (-1, -1, -1))(*indices, kernels_vec)
    return convd_vec.reshape(shape[2:])


def get_spatial_kernels(full=True, normalize=True):
    """
    Returns 3x3 2D gradient kernels: axis-aligned and optionally diagonal.
    First-order gradients are restricted to affect only the central column/row.
    Diagonals affect corners only.

    Args:
        full (bool): Include diagonal first-order gradients if True.
        normalize (bool): Normalize central differences (e.g., 0.5 instead of 1 step).

    Returns:
        dict[str, np.ndarray]: Gradient kernel dictionary.
    """
    s = 0.5 if normalize else 1.0

    # First-order axis-aligned
    kernels = {
        # Central
        "central": np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        # Central x-gradient: only center row, center column
        "central_x": np.array(
            [
                [0.0, 0.0, 0.0],
                [-s, 0.0, s],
                [0.0, 0.0, 0.0],
            ]
        ),
        # Central y-gradient: only center column, center row
        "central_y": np.array(
            [
                [0.0, -s, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, s, 0.0],
            ]
        ),
        # Forward x-gradient
        "forward_x": np.array(
            [
                [0.0, 0.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        # Backward x-gradient
        "backward_x": np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, -1.0, 1.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        # Forward y-gradient
        "forward_y": np.array(
            [
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        # Backward y-gradient
        "backward_y": np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        # Second-order x-gradient: central row only
        "second_xx": np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, -2.0, 1.0],
                [0.0, 0.0, 0.0],
            ]
        ),
        # Second-order y-gradient: central column only
        "second_yy": np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, -2.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        # Laplacian: standard 5-point stencil
        "laplacian": np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, -4.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        ),
    }

    if full:
        # Diagonal central gradients
        kernels.update(
            {
                "central_diag_se": np.array(
                    [
                        [s, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, -s],
                    ]
                ),
                "central_diag_sw": np.array(
                    [
                        [0.0, 0.0, s],
                        [0.0, 0.0, 0.0],
                        [-s, 0.0, 0.0],
                    ]
                ),
                "forward_diag_se": np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                "backward_diag_se": np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ]
                ),
                "forward_diag_sw": np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0],
                        [1.0, 0.0, 0.0],
                    ]
                ),
                "backward_diag_sw": np.array(
                    [
                        [0.0, 0.0, 1.0],
                        [0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ]
                ),
            }
        )

    return kernels


def array_to_kernels(array, npix, k_size):
    reshaped = array.reshape(npix, k_size, npix, k_size)
    return np.transpose(reshaped, (1, 3, 0, 2))


def kernels_to_array(kernels):
    k_size, _, npix, _ = kernels.shape
    permuted = np.transpose(kernels, (2, 0, 3, 1))
    return permuted.reshape(npix * k_size, npix * k_size)


def overlap_1d(m, delta):
    """Overlap of the unit subpixel [m - 1/2 + delta, m + 1/2 + delta] with the pixel [-3/2, 3/2].

    Both are in subpixel units (three subpixels per pixel). The constants m + 2 and 2 - m are
    exact integers, so ``delta`` is never added to a rounded 1/3: a zero shift gives an exact
    overlap of 1 (or 0), in float32 as well as float64.

    This is clip(min((m + 2) + delta, (2 - m) - delta), 0, 1), written so that its derivative
    stays exact for shifts below float32 resolution: a side within one subpixel of full
    overlap is evaluated as 1 - (its deficit), with the deficit taken from an exact integer,
    and the nearer side is picked with ``where`` rather than ``min`` (no tie-splitting).
    """

    def side(c, s):
        # clip(c + s, 0, 1) for integer c
        return np.where(c >= 1, 1.0 - np.clip((1.0 - c) - s, 0.0, 1.0), np.clip(c + s, 0.0, 1.0))

    return np.where(delta <= -m, side(m + 2.0, delta), side(2.0 - m, -delta))


def calc_kernels(deltas):
    """Charge-migration kernels from subpixel boundary shifts.

    ``deltas`` has shape (2, 3, 3, npix, npix): the (x, y) shift of each of the 3x3 subpixels of
    each pixel, in subpixel units (three times the shift in pixels). Returns kernels of shape
    (9, 9, npix, npix): the fraction of each subpixel in the 3x3 pixel neighbourhood that lands
    in the central pixel. Pixels outside the array are unshifted.
    """
    npix = deltas.shape[-1]
    full_deltas = vmap(kernels_to_array)(deltas)  # (2, 3 * npix, 3 * npix)
    padded = np.pad(full_deltas, ((0, 0), (3, 3), (3, 3)))

    # Subpixel index of each window entry relative to the central subpixel of the central pixel
    m = np.arange(-4, 5, dtype=deltas.dtype)
    mx, my = np.meshgrid(m, m)

    def kern_fn(i, j):
        window = dyn_slice(padded, (0, i, j), (2, 9, 9))
        return overlap_1d(mx, window[0]) * overlap_1d(my, window[1])

    indices = 3 * np.indices((npix, npix)).reshape(2, -1)
    kernels_vec = vmap(kern_fn, out_axes=-1)(*indices)
    return kernels_vec.reshape(9, 9, npix, npix)


class PolyKernelModel(zdx.Base):
    knots: jax.Array
    powers: jax.Array
    spatial_encoder: eqx.nn.Conv2d
    bleed_encoder: NNWrapper

    def __init__(self, key=jr.key(0), hidden_width=16, n_hidden_layers=3):
        self.knots = dlu.pixel_coords(3, 1)

        # Coordinate distortion set up
        self.knots = dlu.pixel_coords(3, 1)
        self.powers = np.array(gen_powers(3))
        n_features = np.array(self.powers).size

        # Default convolutional layers
        def Conv2d(in_channels=1, out_channels=1, key=jr.key(0)):
            return eqx.nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                key=key,
                use_bias=False,
            )

        # Spatial gradient encoder
        key, subkey = jr.split(key, 2)
        kernels = np.array(jtu.leaves(get_spatial_kernels()))[:, None]
        spatial_encoder = Conv2d(in_channels=1, out_channels=16, key=subkey)
        spatial_encoder = eqx.tree_at(lambda conv: conv.weight, spatial_encoder, kernels)
        layers = [eqx.nn.Lambda(lambda x: x[None]), spatial_encoder]
        self.spatial_encoder = eqx.nn.Sequential(layers)

        # Convolution layers: Feature extraction from charge/bias distribution
        # First hidden layer: in=16 (fixed by spatial_encoder) -> hidden_width
        # Middle hidden layers: hidden_width -> hidden_width, x(n_hidden_layers - 1)
        # Final layer: hidden_width -> n_features (fixed by distortion polynomial order)
        keys = jr.split(key, n_hidden_layers + 1)

        layers = [
            Conv2d(in_channels=16, out_channels=hidden_width, key=keys[0]),
            eqx.nn.Lambda(nn.relu),
        ]
        for i in range(1, n_hidden_layers):
            layers += [
                Conv2d(in_channels=hidden_width, out_channels=hidden_width, key=keys[i]),
                eqx.nn.Lambda(nn.relu),
            ]
        layers += [Conv2d(in_channels=hidden_width, out_channels=n_features, key=keys[-1])]

        # Construct the encoder
        self.bleed_encoder = NNWrapper(eqx.nn.Sequential(layers))

    def __getattr__(self, key):
        if hasattr(self.bleed_encoder, key):
            return getattr(self.bleed_encoder, key)
        raise AttributeError(f"KernelModel has no attribute {key}")

    def predict_deltas(self, charge):
        """Predict the subpixel shifts, in subpixel units, shape (2, 3, 3, *charge.shape).

        Equal to 3 * (distort_coords(knots, coeffs, powers) - knots), but evaluated on the
        integer knots {-1, 0, 1} with each monomial's coefficient rescaled by 3^(1 - degree),
        so no shift is ever added to or subtracted from a rounded 1/3. Convolutions and the
        polynomial run at HIGHEST precision so GPUs do not truncate them to TF32. That setting
        is a no-op on CPU (bit-identical); its effect on GPU has not yet been measured.
        """
        with jax.default_matmul_precision("highest"):
            spatial_features = self.spatial_encoder(charge)
            coeffs = self.bleed_encoder(spatial_features)

            xpows, ypows = self.powers
            int_knots = np.round(3 * self.knots)  # exactly {-1, 0, 1}
            pow_base = int_knots[0][None] ** xpows[:, None, None]
            pow_base *= int_knots[1][None] ** ypows[:, None, None]  # (n_terms, 3, 3)
            scale = 3.0 ** (1 - xpows - ypows)  # 3, 1, 1/3 for degrees 0, 1, 2

            coeffs = coeffs.reshape(*self.powers.shape, *charge.shape)  # (2, n_terms, npix, npix)
            coeffs = coeffs * scale[None, :, None, None].astype(coeffs.dtype)
            return np.einsum(
                "abij,bxy->axyij", coeffs, pow_base.astype(coeffs.dtype), precision="highest"
            )

    def predict_coords(self, charge):
        """Predicts the distorted subpixel coordinates, in pixels (for visualisation)."""
        return self.knots[:, :, :, None, None] + self.predict_deltas(charge) / 3

    def predict_kernels(self, charge):
        """Predict spatially adaptive transposed convolution kernels."""
        return calc_kernels(self.predict_deltas(charge))

    def __call__(self, charge):
        return self.predict_kernels(charge)


class NonLinearRamp(zdx.Base):
    """ "Dynamic Filter Recurrent Neural Network (DFRNN) to model charge diffusion and
    bleeding."""

    norm: int
    bleed: bool
    time_steps: int = eqx.field(static=True)
    use_charge: bool
    ff_model: PixelSensitivity
    kernel_model: PolyKernelModel

    def __init__(
        self,
        key=jr.key(0),
        time_steps=8,
        norm=2**15,
        SRF=0.1,
        use_charge=True,
        bleed=True,
        hidden_width=16,
        n_hidden_layers=3,
    ):
        self.norm = norm
        self.bleed = bleed
        self.time_steps = time_steps
        self.use_charge = use_charge
        self.kernel_model = PolyKernelModel(
            key=key, hidden_width=hidden_width, n_hidden_layers=n_hidden_layers
        )
        self.ff_model = PixelSensitivity(SRF=SRF)

    def __getattr__(self, key):
        if hasattr(self.kernel_model, key):
            return getattr(self.kernel_model, key)
        elif hasattr(self.ff_model, key):
            return getattr(self.ff_model, key)
        raise AttributeError(f"NonLinearRamp has no attribute {key}")

    def predict_kernels(self, charge):
        # NOTE: This is just for visualisation purposes, and preform redundant calcs
        # it should not be used during normal operation
        return self.kernel_model.predict_kernels(charge)

    def predict_coords(self, charge):
        # NOTE: This is just for visualisation purposes, and preform redundant calcs
        # it should not be used during normal operation
        return self.kernel_model.predict_coords(charge)

    def build_charge_increments(self, illuminance, charge):
        """Charge accumulated since reset at each of the time_steps + 1 samples, shape
        (time_steps + 1, npix, npix), in units of norm, with sensitivity applied.

        ``charge`` (the reset pedestal, in units of norm) drives the kernel model but is not
        added to the output, so the up-the-ramp increments never carry the ~12.5 kDN pedestal
        and keep their float32 precision.
        """
        # Normalise by the time-steps and apply the sensitivity
        illuminance /= self.time_steps
        sensitivity = self.ff_model.sensitivity

        # Dont use the bias if requested
        if not self.use_charge:
            charge = np.zeros_like(charge)

        zero = np.zeros_like(charge)

        # Evolve the charge
        if self.bleed:

            def step(dq, _):
                kernels = self.kernel_model(charge + dq)
                new_dq = dq + apply_kernels_stride(illuminance, kernels)
                return new_dq, new_dq

            _, steps = scan(step, zero, xs=None, length=self.time_steps)

        else:
            # Exactly the bleed branch with zero migration: each step adds the pixel's summed
            # subpixel illuminance (sensitivity is applied once, below).
            step = dlu.downsample(illuminance, 3, mean=False)
            steps = np.cumsum(np.array([step for _ in range(self.time_steps)]), axis=0)

        increments = np.concatenate([zero[None], steps], axis=0)

        # Apply pixel sensitivity
        return increments * dlu.downsample(sensitivity, 3)

    def evolve_illuminance_split(self, illuminance, charge, ngroups):
        """Return (pedestal, increments): the reset pedestal with pixel sensitivity applied,
        shape (npix, npix), and the charge added since reset at each group, shape
        (ngroups, npix, npix). The full ramp is pedestal[None] + increments.

        Keeping them apart lets ReadModel.read_slopes difference the groups without first
        adding and then cancelling the pedestal, which in float32 costs ~12 bits.
        """
        increments = self.build_charge_increments(illuminance / self.norm, charge / self.norm)
        delta = self.norm * interp_ramp(increments, ngroups)
        if not self.use_charge:
            return np.zeros_like(charge), delta
        return charge * dlu.downsample(self.ff_model.sensitivity, 3), delta

    def evolve_illuminance(self, illuminance, charge, ngroups):
        """The full up-the-ramp charge, shape (ngroups, npix, npix)."""
        pedestal, delta = self.evolve_illuminance_split(illuminance, charge, ngroups)
        return pedestal[None] + delta
