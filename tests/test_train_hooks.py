"""Trainer.train's grad_fn and norm_fn hooks, as the previous Trainer had them."""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import optax
import pytest
import zodiax as zdx

from amigo.optimisation import Trainer


class Toy(zdx.Base):
    positions: dict
    spectra: dict

    def __init__(self):
        self.positions = {"a": np.array([1.0, 2.0])}
        self.spectra = {"a": np.array(0.5), "b": np.array(-0.3)}


def residual_fn(model, args):
    # Different scales and a coupling between positions and spectra, so the diagonal and full
    # normalisations both differ from the identity. The spectra want +-2, outside a +-0.8 clip.
    p, sa, sb = model.positions["a"], model.spectra["a"], model.spectra["b"]
    return np.concatenate(
        [10 * (p - np.array([3.0, -1.0])) + 2 * (sa - 2.0), 0.5 * np.stack([sa - 2.0, sb + 2.0])]
    )


def trainer(method):
    t = Trainer(residual_fn=residual_fn)
    return t if method is None else t.normalise(Toy(), ["positions", "spectra"], method=method)


def optimisers():
    return {"positions": optax.sgd(0.2), "spectra": optax.sgd(0.2)}


def losses_and_parameters(result):
    return result.losses, result.parameter_history


@pytest.mark.parametrize("method", [None, "diagonal", "full"])
def test_identity_hooks_change_nothing(method):
    plain = trainer(method).train(Toy(), optimisers(), epochs=10)
    hooked = trainer(method).train(
        Toy(),
        optimisers(),
        epochs=10,
        grad_fn=lambda model, grads, args: grads,
        norm_fn=lambda model, args: (model, args),  # the previous Trainer's return form
    )
    assert np.allclose(plain.losses, hooked.losses, rtol=1e-12, atol=1e-14)
    for path, values in plain.parameter_history.items():
        assert np.allclose(values, hooked.parameter_history[path], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", [None, "diagonal", "full"])
def test_norm_fn_clips_the_spectra(method):
    def clip(model, args):
        spectra = jax.tree.map(lambda x: np.clip(x, -0.8, 0.8), model.spectra)
        return model.set("spectra", spectra), args

    free = trainer(method).train(Toy(), optimisers(), epochs=30)
    clipped = trainer(method).train(Toy(), optimisers(), epochs=30, norm_fn=clip)
    assert max(float(np.abs(v).max()) for k, v in free.parameter_history.items() if "spectra" in k) > 0.8
    spectra = [v for k, v in clipped.parameter_history.items() if k.startswith("spectra")]
    assert all(float(np.abs(values).max()) <= 0.8 + 1e-12 for values in spectra)
    # and the clip acted: some spectrum sat exactly on the bound
    assert any(bool(np.any(np.isclose(np.abs(values), 0.8, rtol=0, atol=1e-12))) for values in spectra)


def test_grad_fn_reweights_one_parameter():
    frozen = trainer("diagonal").train(
        Toy(),
        optimisers(),
        epochs=10,
        grad_fn=lambda model, grads, args: grads.multiply("spectra.b", 0.0),
    )
    assert np.allclose(frozen.parameter_history["spectra.b"], -0.3)
    assert not np.allclose(frozen.parameter_history["spectra.a"], 0.5)
    assert not np.allclose(frozen.parameter_history["positions.a"], np.array([1.0, 2.0]))
