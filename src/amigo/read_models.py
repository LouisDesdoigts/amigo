# import pkg_resources as pkg
from importlib import resources
import equinox as eqx
import jax
import jax.numpy as np
from jax import Array, vmap
from jax.scipy.signal import convolve
import dLux as dl
import dLux.utils as dlu
from dLux.layers.detector_layers import DetectorLayer
from dLux.detectors import LayeredDetector
import zodiax as zdx
from abc import abstractmethod


class ReadLayer(DetectorLayer):

    @abstractmethod
    def apply(self, ramp):
        pass

    def __call__(self, ramp):
        return self.apply(ramp)


class DarkCurrent(ReadLayer):
    """The dark signal of a ramp.

    ``dark_current`` is the rate per group, the same in every group. ``dark_transient`` is the
    settling after reset: each pixel's extra rate in each of the first group pairs (pair ``k`` runs
    from group ``k`` to group ``k + 1``), shape ``(pairs, 80, 80)``, on top of ``dark_current``;
    later pairs have none. With no pairs (the default) the dark is constant along the ramp.
    """

    dark_current: Array
    dark_transient: Array
    per_pixel: bool

    def __init__(self, dark_current, per_pixel=False, transient_pairs=0):
        self.dark_current = np.array(dark_current, float)
        self.dark_transient = np.zeros((transient_pairs, 80, 80))
        self.per_pixel = per_pixel

        if self.per_pixel:
            assert self.dark_current.shape == (80, 80)
        elif not self.per_pixel:
            assert self.dark_current.shape == ()

    def apply(self, ramp):
        ngroups = len(ramp.data)
        group_range = np.arange(ngroups) + 1
        if self.per_pixel:
            dark_current = self.dark_current * group_range[:, None, None]
        else:
            dark_current = (self.dark_current * group_range)[..., None, None]
        ramp = ramp.add("data", dark_current)

        pairs = len(self.dark_transient)
        if pairs == 0:
            return ramp
        # group g holds the settling of the pairs before it: none in the first group, all of it
        # from group pairs + 1 on
        settled = np.concatenate([np.zeros((1, 80, 80)), np.cumsum(self.dark_transient, axis=0)])
        return ramp.add("data", settled[np.minimum(np.arange(ngroups), pairs)])


class IPC(ReadLayer):
    ipc: Array

    def __init__(self, ipc):
        self.ipc = np.array(ipc, float)

    def apply(self, ramp):
        return ramp.set("data", self.convolve(ramp.data))

    def convolve(self, data):
        """Convolve each (npix, npix) frame of data with the IPC kernel at full precision."""
        conv_fn = lambda x: convolve(x, self.ipc, mode="same", precision="highest")
        return vmap(conv_fn)(data)


class PixelNonLinearity(ReadLayer):
    """Assumes that the bias has already been added to the ramp"""

    non_linearity: jax.Array
    gain: jax.Array

    def __init__(self, gain=1.61, poly_order=2):
        self.gain = np.array(gain, float)
        self.non_linearity = np.zeros((poly_order - 1, 80, 80))

    def apply(self, ramp):
        # Get the non-linear, per-pixel gain form voltage to counts
        # Assumes that bias has already been added back into the ramp
        # the ramp here is actually the _voltage_ in each pixel
        electrons = ramp.data / 2**16
        # coeffs = self.non_linearity.at[-1].add(np.ones_like(data[0]))

        shape = (1, *electrons.shape[-2:])
        coeffs = np.concatenate([self.non_linearity, np.ones(shape), np.zeros(shape)], axis=0)
        # coeffs = np.concatenate([coeffs, np.zeros((1, *data.shape[-2:]))], axis=0)
        counts = np.polyval(coeffs, electrons)
        return ramp.set("data", (counts * 2**16) / self.gain)

    def difference(self, pedestal, increments):
        """Group differences of apply(), without forming and then cancelling the pedestal.

        The input ramp is pedestal[None] + increments. Writing the response as
        P(u) = u + sum_k c_k u^k (u = ramp / 2^16), each difference is factored as
        P(b) - P(a) = (b - a) * (1 + sum_k c_k sum_r b^r a^(k-1-r)),
        with b - a taken from the pedestal-free increments. Returns (ngroups - 1, npix, npix).
        """
        scale = 2**16
        du = np.diff(increments, axis=0) / scale
        u = (pedestal[None] + increments) / scale
        u_lo, u_hi = u[:-1], u[1:]

        # non_linearity[i] multiplies u^(n + 1 - i), with n = len(non_linearity)
        n = len(self.non_linearity)
        factor = np.ones_like(du)
        for i, coeff in enumerate(self.non_linearity):
            k = n + 1 - i
            factor += coeff * sum(u_hi**r * u_lo ** (k - 1 - r) for r in range(k))
        return du * factor * scale / self.gain


class Amplifier(ReadLayer):
    one_on_fs: Array
    axis: int = eqx.field(static=True)

    def __init__(self, one_on_fs=None, axis=1):
        if one_on_fs is not None:
            self.one_on_fs = np.array(one_on_fs, float)
        else:
            self.one_on_fs = None
        self.axis = int(axis)

    def apply(self, ramp):

        if self.one_on_fs is None:
            return ramp

        def read_fn(coeffs):
            xs = np.linspace(-1, 1, coeffs.shape[0])
            return np.rot90(vmap(lambda coeffs: np.polyval(coeffs, xs))(coeffs))

        return ramp.add("data", vmap(read_fn)(self.one_on_fs))


class ReadModel(LayeredDetector):

    def __init__(
        self,
        dark_current=0.44,
        ipc=True,
        one_on_fs=None,
        gain=1.61,
        per_pixel_dark=False,
        dark_transient_pairs=0,
    ):

        if ipc:
            # NOTE change this back when actually putting inside amigo package
            # file_path = resources.files(__package__) / "data" / "SUB80_ipc.npy"
            file_path = resources.files("amigo") / "data" / "SUB80_ipc.npy"
            ipc = IPC(np.load(file_path))
        else:
            ipc = None

        if per_pixel_dark and type(dark_current) == float:
            dark_current = dark_current * np.ones((80, 80))

        layers = [
            (
                "read",
                DarkCurrent(
                    dark_current, per_pixel=per_pixel_dark, transient_pairs=dark_transient_pairs
                ),
            ),
            ("pixel_non_linearity", PixelNonLinearity(gain=gain)),
            ("IPC", ipc),
            ("amplifier", Amplifier(one_on_fs)),
        ]
        # dLux's LayeredDetector only takes layers: leave IPC out when it is off
        super().__init__([(name, layer) for name, layer in layers if layer is not None])

    def read_slopes(self, pedestal, increments):
        """Group differences of the read ramp, shape (ngroups - 1, npix, npix).

        Equal to np.diff(self(Ramp(pedestal[None] + increments)).data, axis=0), but the reset
        pedestal is never added to the increments and then cancelled by the difference, which
        is what costs float32 its precision. Linear layers before the non-linearity act on
        (pedestal, increments); layers after it act on the differences directly.
        """
        slopes = None  # set once the non-linearity has been differenced
        for layer in self.layers.values():
            if isinstance(layer, (DarkCurrent, Amplifier)):
                # Additive and independent of the ramp: evaluate on a zero ramp
                zero = dl.PSF(np.zeros_like(increments), 1.0)
                offsets = layer(zero).data
                if slopes is None:
                    increments = increments + offsets
                else:
                    slopes = slopes + np.diff(offsets, axis=0)
            elif isinstance(layer, PixelNonLinearity):
                slopes = layer.difference(pedestal, increments)
            elif isinstance(layer, IPC):
                if slopes is None:
                    pedestal = layer.convolve(pedestal[None])[0]
                    increments = layer.convolve(increments)
                else:
                    slopes = layer.convolve(slopes)
            else:
                raise TypeError(
                    f"read_slopes does not know how to difference {type(layer).__name__}; "
                    "use np.diff(read_model(ramp).data, axis=0)"
                )
        if slopes is None:
            slopes = np.diff(increments, axis=0)
        return slopes


# def gen_fourier_signal(single_ramp, coeffs, period=1024):
#     orders = np.arange(len(coeffs)) + 1
#     xs = vmap(lambda order: order * 2 * np.pi * single_ramp / period)(orders)
#     basis = np.vstack([np.sin(xs), np.cos(xs)])
#     return np.dot(coeffs.flatten(), basis)


# class ADC(dl.detector_layers.DetectorLayer):
#     # TODO: Add the fourier basis into this class, rather than re-generate it. Maybe
#     # make it a new class though, so one can descend on the period
#     ADC_coeffs: Array
#     period: int = eqx.field(static=True)

#     def __init__(self, ADC_coeffs=None, period=1024):
#         if ADC_coeffs is None:
#             ADC_coeffs = np.zeros((1, 2))
#         # if ADC_coeffs[0, 0] == 0:
#         #     ADC_coeffs = ADC_coeffs.at[0, 0].set(1.5)
#         self.ADC_coeffs = np.array(ADC_coeffs, float)
#         self.period = int(period)

#     def apply(self, ramp):
#         data = ramp.data
#         apply_fn = vmap(lambda x: gen_fourier_signal(x, self.ADC_coeffs, self.period))
#         correction = apply_fn(data.reshape(len(data), -1).T).T.reshape(data.shape)
#         return ramp.add("data", correction)


# class PixelBias(dl.detector_layers.DetectorLayer):
#     bias: Array

#     def __init__(self, bias=None):
#         if bias is not None:
#             self.bias = np.array(bias, float)
#         else:
#             self.bias = bias

#     def apply(self, ramp):
#         if self.bias is None:
#             return ramp
#         return ramp.add("data", self.bias)
#
