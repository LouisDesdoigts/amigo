"""The dark's settling transient after reset (`DarkCurrent.dark_transient`): what it adds to a ramp,
that the default adds nothing, that the instrument state carries it, and where its gradient stops."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import jax

jax.config.update("jax_enable_x64", True)
import dLux.utils as dlu
import jax.numpy as np
import numpy as onp

from amigo.files import load_instrument_state, save_instrument_state
from amigo.model_fits import ModelFit
from amigo.ramp_models import Ramp
from amigo.read_models import ReadModel

from test_files_instrument_state import EPOCHS, model as synthetic

PAIRS, DARK, GAIN = 6, 0.25, 2.0


def ramp_of(ngroups, seed=1):
    data = onp.random.default_rng(seed).normal(100.0, 5.0, (ngroups, 80, 80))
    return Ramp(np.asarray(data), dlu.arcsec2rad(0.065))


def transient(seed=2):
    return np.asarray(onp.random.default_rng(seed).normal(0.0, 0.3, (PAIRS, 80, 80)))


class DarkTransient(unittest.TestCase):
    def test_no_pairs_is_the_constant_dark(self):
        for ngroups in (2, 13):
            ramp = ramp_of(ngroups)
            read = ReadModel(ipc=False, dark_current=DARK, gain=GAIN)
            expected = (ramp.data + DARK * np.arange(1, ngroups + 1)[:, None, None]) / GAIN
            self.assertTrue(np.allclose(read(ramp), expected, rtol=0, atol=1e-12))
            self.assertEqual(read.dark_transient.shape, (0, 80, 80))

    def test_each_pair_moves_its_own_slope(self):
        """Pair k changes the slope from group k to k + 1 by its transient over the gain; the first
        group and the slopes after the last pair do not change."""
        T = transient()
        for ngroups in (2, 4, PAIRS + 1, 13):
            ramp = ramp_of(ngroups)
            plain = ReadModel(ipc=False, dark_current=DARK, gain=GAIN)
            read = ReadModel(
                ipc=False, dark_current=DARK, gain=GAIN, dark_transient_pairs=PAIRS
            ).set("dark_transient", T)
            change = np.diff(read(ramp), axis=0) - np.diff(plain(ramp), axis=0)
            later = np.zeros((max(ngroups - 1 - PAIRS, 0), 80, 80))
            expected = np.concatenate([T, later])[: ngroups - 1] / GAIN
            self.assertTrue(np.allclose(change, expected, rtol=0, atol=1e-12))
            self.assertTrue(np.array_equal(read(ramp)[0], plain(ramp)[0]))

    def test_instrument_state_round_trip(self):
        T = transient()
        instrument = synthetic(True)
        for pairs in (PAIRS, 0):
            read = ReadModel(ipc=True, per_pixel_dark=True, dark_transient_pairs=pairs)
            instrument.read = read.set("dark_transient", T[:pairs])
            with TemporaryDirectory() as folder:
                save_instrument_state(Path(folder) / "state", instrument, fourier_epochs=EPOCHS)
                loaded = load_instrument_state(Path(folder) / "state")["read"].dark_transient
            self.assertEqual(loaded.shape, (pairs, 80, 80))
            self.assertTrue(np.array_equal(loaded, T[:pairs]))

    def test_gradient_stops_with_the_dark_currents(self):
        """Exposures other than darks send no gradient to the dark current or its transient."""

        class Holder(SimpleNamespace):
            def set(self, names, values):
                return Holder(**{**self.__dict__, **dict(zip(names, values))})

        def through(values):
            holder = Holder(dark_current=np.array(1.0), dark_transient=values)
            return np.sum(ModelFit.nuke_dark_grads(None, holder).dark_transient ** 2)

        self.assertEqual(float(np.max(np.abs(jax.grad(through)(transient())))), 0.0)


if __name__ == "__main__":
    unittest.main()
