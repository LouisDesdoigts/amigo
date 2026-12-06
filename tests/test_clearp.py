"""Geometry, STPSF alignment, autodiff, and AMIOptics integration tests for CLEARP."""

import gc
from importlib import resources
import os
import tempfile
from unittest import TestCase

import dLux as dl
import dLux.utils as dlu
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import amigo
from amigo.clearp import (
    CLEARP_DEFAULT_PAD_FACTOR,
    CLEARP_PAR_RADIUS,
    CLEARP_VANE_WIDTH,
    JWST_CIRCUMSCRIBED_DIAMETER,
    ClearpPARMask,
    DynamicClearPupil,
    OTEPrimary,
    StaticClearPupil,
    build_clearp_optics,
    clearp_standard_opds,
    load_clearp_opds,
    prepare_camino_wfs_opd,
    save_clearp_opds,
)
from amigo.opd import ptt_defocus, pupil_metric
from amigo.optical_models import AMIOptics


class TestClearpPupil(TestCase):
    @classmethod
    def setUpClass(cls):
        jax.config.update("jax_enable_x64", True)

    def tearDown(self):
        jax.clear_caches()
        gc.collect()

    def test_lazy_package_export(self):
        self.assertIs(amigo.clearp.DynamicClearPupil, DynamicClearPupil)
        self.assertIs(amigo.clearp.StaticClearPupil, StaticClearPupil)

    def test_revw_ote_matches_amigo_primary_after_exit_pupil_y_flip(self):
        primary_path = resources.files("amigo") / "data" / "primary.npy"
        primary_ent = np.load(primary_path).astype(np.float64)
        expected_exit = np.flipud(primary_ent)

        pupil = DynamicClearPupil(
            ote_version="revw", pad_factor=1.0, npixels=1024, oversample=3, softness=0.5
        )
        ote_exit = np.asarray(pupil.calc_ote_mask())

        diff = ote_exit - expected_exit
        rms = float(np.sqrt(np.mean(diff**2)))
        frac_gt_005 = float(np.mean(np.abs(diff) > 0.05))
        rel_area_err = abs(ote_exit.sum() - expected_exit.sum()) / expected_exit.sum()

        self.assertLess(rms, 0.002)
        self.assertEqual(frac_gt_005, 0.0)
        self.assertLess(rel_area_err, 1e-4)

        # Confirm that omitting the exit-pupil Y-flip fails badly (single strut flips +Y <-> -Y).
        unflipped_rms = float(np.sqrt(np.mean((ote_exit - primary_ent) ** 2)))
        self.assertGreater(unflipped_rms, 0.15)

    def test_flight_ote_smss_area_and_features(self):
        pupil_revw = DynamicClearPupil(ote_version="revw", npixels=256, oversample=3)
        revw = np.asarray(pupil_revw.calc_ote_mask())
        flight = np.asarray(
            DynamicClearPupil(ote_version="flight", npixels=256, oversample=3).calc_ote_mask()
        )
        # Flight V1 SMSS narrows the -Y vertical strut (+area) and adds mid-boom hinge knuckles
        # on the +60/+120 deg upper diagonal struts (-area), giving ~ -0.125% net OTE area change.
        rel_delta = (flight.sum() - revw.sum()) / revw.sum()
        self.assertLess(rel_delta, -0.0005)
        self.assertGreater(rel_delta, -0.0025)

        coords = np.asarray(dlu.pixel_coords(256, pupil_revw.diameter))
        # Upper half (y > 0.9 m) loses area from diagonal-strut hinge knuckles:
        upper = coords[1] > 0.9
        self.assertLess(float((flight - revw)[upper].sum()), -1.0)
        # Lower vertical strut shaft (-2.0 < y < -0.8, |x| < 0.15) gains area from narrower strut:
        lower_shaft = (coords[1] > -2.0) & (coords[1] < -0.8) & (np.abs(coords[0]) < 0.15)
        self.assertGreater(float((flight - revw)[lower_shaft].sum()), 0.5)

    def test_clearp_vane_orientations_rotation_sign_and_outer_stop_clipping(self):
        n = 256
        pupil_zero = DynamicClearPupil(shift=(0.0, 0.0), rotation=0.0, npixels=n, oversample=3)
        coords = np.asarray(dlu.pixel_coords(n, pupil_zero.diameter))
        xx, yy = coords[0], coords[1]
        rr = np.hypot(xx, yy)

        par_zero = np.asarray(pupil_zero.calc_par_mask())

        # Inside PAR disk (r < 0.95 m): completely occulted (0); open annulus away from vanes: 1.
        self.assertLess(float(par_zero[rr < 0.95].max()), 1e-6)
        open_probe = (np.abs(xx - 2.0) < 0.1) & (np.abs(yy + 0.5) < 0.1)
        self.assertGreater(float(par_zero[open_probe].min()), 1.0 - 1e-6)

        # Verify the 3 occulting PAR vanes sit at -90 deg (-Y), +30 deg, +150 deg (NOT +90 deg!).
        for angle_deg in (-90.0, 30.0, 150.0):
            rad = np.deg2rad(angle_deg)
            px, py = 2.2 * np.cos(rad), 2.2 * np.sin(rad)
            probe = np.hypot(xx - px, yy - py) < 0.06
            self.assertLess(float(par_zero[probe].max()), 1e-6)
        opposite_probe = np.hypot(xx - 0.0, yy - 2.2) < 0.08  # +90 deg (+Y) is open in CLEARP
        self.assertGreater(float(par_zero[opposite_probe].min()), 1.0 - 1e-6)

        # Positive rotation (+18 deg CCW) must rotate the -90 deg vane to -72 deg (NOT -108 deg).
        pupil_rot = DynamicClearPupil(shift=(0.0, 0.0), rotation=18.0, npixels=n, oversample=3)
        par_rot = np.asarray(pupil_rot.calc_par_mask())
        ccw_probe = np.hypot(
            xx - 2.2 * np.cos(np.deg2rad(-72.0)), yy - 2.2 * np.sin(np.deg2rad(-72.0))
        ) < 0.05
        cw_probe = np.hypot(
            xx - 2.2 * np.cos(np.deg2rad(-108.0)), yy - 2.2 * np.sin(np.deg2rad(-108.0))
        ) < 0.05
        self.assertLess(float(par_rot[ccw_probe].max()), 1e-6)
        self.assertGreater(float(par_rot[cw_probe].min()), 1.0 - 1e-6)

        # At nominal flight shear (+2.43%, -1.41%), the physical tricontagon stop clips 0% of OTE,
        # matching outer_stop="none", whereas STPSF's 39 mm circle clips ~1.1% of OTE area.
        m_tric = np.asarray(
            DynamicClearPupil(outer_stop="tricontagon", npixels=n, oversample=3).calc_mask()
        )
        m_none = np.asarray(
            DynamicClearPupil(outer_stop="none", npixels=n, oversample=3).calc_mask()
        )
        m_circ = np.asarray(
            DynamicClearPupil(outer_stop="circular", npixels=n, oversample=3).calc_mask()
        )
        ote_area = float(np.asarray(pupil_zero.calc_ote_mask()).sum())
        np.testing.assert_allclose(m_tric, m_none, atol=1e-7)
        loss_tric = 1.0 - m_tric.sum() / ote_area
        loss_circ = 1.0 - m_circ.sum() / ote_area
        self.assertAlmostEqual(loss_tric, 0.1453, places=2)
        self.assertAlmostEqual(loss_circ, 0.1544, places=2)
        self.assertGreater(loss_circ - loss_tric, 0.008)

    def test_off_optimum_gradients_match_central_finite_differences(self):
        n = 96
        lam = 4.3e-6
        ps_rad = dlu.arcsec2rad(0.065524085)
        ps_m = 18e-6
        fl = ps_m / ps_rad
        to_focal = dl.MFTPropagator(
            [("ThinLens", dl.ABCDConjugatePlane(fl)), ("FreeSpace", dl.ABCDFreeSpace(15e-6))],
            dl.CoordSpec(n=24, d=ps_m),
        )
        offset = jnp.array([dlu.arcsec2rad(0.37), dlu.arcsec2rad(-0.23)])

        # Generic asymmetric, off-optimum, non-unit-flux test configuration
        grid_1d = jnp.linspace(-1.0, 1.0, 24)
        yy, xx = jnp.meshgrid(grid_1d, grid_1d, indexing="ij")
        weights_img = 1.7 + 0.45 * xx - 0.31 * yy + 0.22 * xx * yy

        base_ote = OTEPrimary(
            shift=(-0.031, 0.024),
            rotation=-0.42,
            positions=0.015 * jnp.linspace(-1.0, 1.0, 34),
            strut_widths=(0.114, 0.129, 0.121),
            strut_angles=(0.35, 149.6, 210.4),
            strut_offsets=(0.008, -0.011, 0.006),
            knuckle_pos=(1.89, -0.018),
            knuckle_axes=(0.248, 0.101),
            knuckle_tilt=6.4,
            damper_width_scale=1.06,
            ote_version="flight",
        )
        base_par = ClearpPARMask(
            shift=(0.143, -0.087),
            rotation=1.35,
            par_offset=(0.019, -0.014),
            par_radius=CLEARP_PAR_RADIUS * 1.012,
            par_harmonics=jnp.array(
                [[0.012, -0.008, 0.005, -0.004], [-0.009, 0.011, -0.006, 0.003]]
            ),
            vane_widths=(
                CLEARP_VANE_WIDTH * 0.985,
                CLEARP_VANE_WIDTH * 1.021,
                CLEARP_VANE_WIDTH * 0.964,
            ),
            vane_angles=(0.45, 119.7, 240.3),
            vane_offsets=(0.012, -0.009, 0.007),
            outer_stop="circular",
        )
        base_pupil = DynamicClearPupil(
            ote=base_ote,
            par=base_par,
            npixels=n,
            oversample=2,
            softness=1.5,
            normalise=False,
        )

        def objective(pupil):
            wf = dl.Wavefront(lam, n, pupil.diameter).tilt(offset)
            wf = dl.Flip(0)(wf)
            wf = pupil(wf)
            psf = 2.7 * to_focal(wf).psf * (n**4)
            return jnp.sum(weights_img * psf)

        grad_tree = eqx.filter_jit(eqx.filter_grad(objective))(base_pupil)
        eval_obj = eqx.filter_jit(objective)

        # Scalar and vector geometric parameters checked against central finite differences
        checked_paths = (
            "shift",
            "rotation",
            "par_offset",
            "par_radius",
            "par_harmonics",
            "vane_widths",
            "vane_angles",
            "vane_offsets",
            "ote_shift",
            "ote_rotation",
            "ote.strut_widths",
            "ote.knuckle_pos",
            "ote.knuckle_axes",
            "ote.knuckle_tilt",
            "ote.damper_width_scale",
        )
        for path in checked_paths:
            val0 = base_pupil.get(path)
            g_ad = np.asarray(grad_tree.get(path))
            eps = 1e-6 if ("rotation" in path or "angle" in path or "tilt" in path) else 1e-7
            if val0.ndim == 0:
                f_hi = float(eval_obj(base_pupil.set(path, val0 + eps)))
                f_lo = float(eval_obj(base_pupil.set(path, val0 - eps)))
                g_fd = (f_hi - f_lo) / (2.0 * eps)
                self.assertNotAlmostEqual(g_fd, 0.0, msg=f"Zero gradient for {path}")
                np.testing.assert_allclose(g_ad, g_fd, rtol=2e-4, atol=1e-7, err_msg=path)
            else:
                g_fd_flat = np.zeros(val0.size, dtype=float)
                flat0 = val0.reshape(-1)
                for k in range(flat0.size):
                    step = jnp.zeros_like(flat0).at[k].set(eps).reshape(val0.shape)
                    f_hi = float(eval_obj(base_pupil.set(path, val0 + step)))
                    f_lo = float(eval_obj(base_pupil.set(path, val0 - step)))
                    g_fd_flat[k] = (f_hi - f_lo) / (2.0 * eps)
                g_fd = g_fd_flat.reshape(g_ad.shape)
                self.assertGreater(np.linalg.norm(g_fd), 1e-5, msg=f"Tiny gradient for {path}")
                np.testing.assert_allclose(g_ad, g_fd, rtol=2e-4, atol=1e-7, err_msg=path)

        # Check directional derivative along a generic segment-position perturbation
        seg_dir = jnp.sin(jnp.arange(1, 35, dtype=jnp.float64))
        seg_dir = seg_dir / jnp.linalg.norm(seg_dir)
        g_seg = np.asarray(grad_tree.get("segment_positions"))
        d_ad = float(np.dot(g_seg, np.asarray(seg_dir)))
        p0 = base_pupil.get("segment_positions")
        eps_seg = 1e-7
        d_fd = float(
            eval_obj(base_pupil.set("segment_positions", p0 + eps_seg * seg_dir))
            - eval_obj(base_pupil.set("segment_positions", p0 - eps_seg * seg_dir))
        ) / (2.0 * eps_seg)
        self.assertGreater(abs(d_fd), 1e-4)
        np.testing.assert_allclose(d_ad, d_fd, rtol=2e-4, atol=1e-7)

    def test_symmetric_tie_configuration_has_finite_jit_gradients_and_hessian(self):
        n = 64
        pupil_sym = DynamicClearPupil(
            shift=(0.0, 0.0),
            rotation=0.0,
            npixels=n,
            oversample=2,
            softness=1.2,
        )
        coords = dlu.pixel_coords(n, pupil_sym.diameter)
        weight = 1.0 + 0.3 * coords[0] - 0.2 * coords[1] + 0.15 * coords[0] ** 2

        @jax.jit
        def loss(vec):
            sx, sy, rot, vw0, vw1, vw2 = vec
            p = pupil_sym.set(
                ["shift", "rotation", "vane_widths"],
                [jnp.array([sx, sy]), rot, jnp.array([vw0, vw1, vw2])],
            )
            return jnp.sum(weight * p.calc_mask())

        x0 = jnp.array(
            [0.0, 0.0, 0.0, CLEARP_VANE_WIDTH, CLEARP_VANE_WIDTH, CLEARP_VANE_WIDTH]
        )
        g = np.asarray(jax.jit(jax.grad(loss))(x0))
        h = np.asarray(jax.jit(jax.hessian(loss))(x0))
        self.assertTrue(np.all(np.isfinite(g)))
        self.assertTrue(np.all(np.isfinite(h)))

    def test_clearp_standard_opds_orthogonality_and_ami_optics_integration(self):
        n = 96
        dyn = DynamicClearPupil(
            npixels=n,
            oversample=2,
            opds="standard",
            fourier_modes=5,
            include_segment_ptt=True,
        )
        stat = dyn.to_static()
        np.testing.assert_allclose(dyn.calc_mask(), stat.transmission, atol=1e-14)

        # 18 segments * 3 plane modes - 4 global (piston, tip, tilt, defocus) = 50 modes
        self.assertEqual(stat.get("ptt_coeffs").shape, (50,))
        self.assertEqual(stat.get("zernike_coeffs").shape, (6,))

        metric = np.asarray(pupil_metric(stat.sparse_apertures() ** 2))[0]
        coords = dlu.pixel_coords(n, stat.diameter)[None]
        gauge = np.asarray(ptt_defocus(coords))[:, 0]  # (4, n, n)

        # Each unit coefficient (1 nm) must give 1e-9 m pupil-weighted RMS and zero PTT+defocus
        for alias_name in ("zernike_coeffs", "fourier_coeffs", "ptt_coeffs"):
            vec = stat.get(alias_name)
            stamps = []
            for idx in range(min(len(vec), 6)):
                unit = jnp.zeros_like(vec).at[idx].set(1.0)
                opd_map_m = np.asarray(stat.set(alias_name, unit).calc_aberrations())
                w_rms = float(np.sqrt(np.sum(metric * opd_map_m**2)))
                np.testing.assert_allclose(w_rms, 1e-9, rtol=1e-6, atol=1e-15)
                for g_mode in gauge:
                    overlap = float(np.sum(metric * opd_map_m * g_mode))
                    self.assertLess(abs(overlap), 1e-18)
                stamps.append(opd_map_m)
            # Mutual orthogonality within each group
            stamps = np.stack(stamps)
            gram = np.einsum("aij,bij,ij->ab", stamps, stamps, metric) / 1e-18
            np.testing.assert_allclose(gram, np.eye(len(stamps)), atol=1e-10)

        # Cross-orthogonality between Zernike and Fourier spans
        z0 = np.asarray(
            stat.set("zernike_coeffs", jnp.zeros(6).at[0].set(1.0)).calc_aberrations()
        )
        f0 = np.asarray(
            stat.set(
                "fourier_coeffs", jnp.zeros_like(stat.get("fourier_coeffs")).at[0].set(1.0)
            ).calc_aberrations()
        )
        self.assertLess(abs(float(np.sum(metric * z0 * f0))) / 1e-18, 1e-10)

        # Plug directly into AMIOptics without modifying AMIOptics or opd.py
        optics = build_clearp_optics(
            pupil_mask=stat,
            nwavels=3,
            filters=["F380M", "F430M", "F480M"],
            psf_npixels=32,
            oversample=2,
            zernike_coeffs={
                "F380M": jnp.zeros(6),
                "F430M": jnp.array([15.0, -10.0, 5.0, 0.0, 0.0, 0.0]),
                "F480M": jnp.zeros(6),
            },
        )
        opt_430 = optics.for_filter("F430M")
        wavels, weights = opt_430.filters["F430M"]
        psf_stat = np.asarray(opt_430.propagate(wavels, weights=weights))
        self.assertEqual(psf_stat.shape, (64, 64))
        self.assertTrue(np.all(np.isfinite(psf_stat)))
        self.assertGreater(float(psf_stat.sum()), 0.5)

        # Dynamic and static pupils with identical coefficients must produce identical PSFs
        optics_dyn = AMIOptics(
            nwavels=3,
            filters=["F430M"],
            wf_npixels=n,
            diameter=dyn.diameter,
            psf_npixels=32,
            oversample=2,
            pupil_mask=dyn,
            zernike_coeffs={"F430M": jnp.array([15.0, -10.0, 5.0, 0.0, 0.0, 0.0])},
        ).for_filter("F430M")
        psf_dyn = np.asarray(optics_dyn.propagate(wavels, weights=weights))
        np.testing.assert_allclose(psf_dyn, psf_stat, rtol=1e-12, atol=1e-14)

        # Verify clearp_standard_opds also upgrades an opds=None pupil cleanly
        upgraded = clearp_standard_opds(
            StaticClearPupil(npixels=64, oversample=2),
            fourier_modes=5,
            include_segment_ptt=False,
        )
        self.assertIn("fourier", upgraded.opds)
        self.assertIn("zernike", upgraded.opds)
        self.assertNotIn("ptt", upgraded.opds)

    def test_camino_wfs_opd_sign_flip_edge_resampling_and_ncpa_layer(self):
        n = 96
        diam = JWST_CIRCUMSCRIBED_DIAMETER
        lam = 4.3e-6
        coords_ent = np.asarray(dlu.pixel_coords(n, diam))
        supp_ent = np.hypot(coords_ent[0], coords_ent[1]) <= 0.46 * diam

        # Build an asymmetric ~60 nm RMS entrance-pupil OTE OPD (orthogonal to Z1..Z4 on supp_ent)
        z_ent = np.asarray(dlu.zernike_basis(list(range(1, 12)), coords_ent, diam)) * np.sqrt(
            supp_ent.sum()
        )
        raw_ote = np.where(
            supp_ent,
            45e-9 * z_ent[6] - 32e-9 * z_ent[7] + 28e-9 * z_ent[9] - 19e-9 * z_ent[10],
            0.0,
        )
        c14, *_ = np.linalg.lstsq(z_ent[:4, supp_ent].T, raw_ote[supp_ent], rcond=None)
        true_ote_ent = np.where(supp_ent, raw_ote - np.tensordot(c14, z_ent[:4], axes=1), 0.0)
        sensing_si_ent = np.where(supp_ent, 25e-9 * z_ent[4] - 18e-9 * z_ent[5], 0.0)
        c14_si, *_ = np.linalg.lstsq(z_ent[:4, supp_ent].T, sensing_si_ent[supp_ent], rcond=None)
        sensing_si_ent = np.where(
            supp_ent, sensing_si_ent - np.tensordot(c14_si, z_ent[:4], axes=1), 0.0
        )
        spurious_z14 = np.where(
            supp_ent,
            110e-9 * z_ent[0] - 80e-9 * z_ent[1] + 65e-9 * z_ent[2] - 40e-9 * z_ent[3],
            0.0,
        )
        camino_raw_ent = true_ote_ent + sensing_si_ent + spurious_z14

        wfs_opd = prepare_camino_wfs_opd(
            camino_raw_ent,
            sensing_si_opd_ent=sensing_si_ent,
            npixels=n,
            diameter=diam,
            support=supp_ent,
            project_z1_z4=True,
        )
        self.assertEqual(wfs_opd.shape, (1, n, n))

        # Check Z1..Z4 projection removes piston/tip/tilt/defocus and leaves true_ote_ent intact
        z14_exit = np.asarray(dlu.zernike_basis([1, 2, 3, 4], coords_ent, diam))
        supp_exit = np.flipud(supp_ent)
        for mode in z14_exit:
            overlap = abs(float(np.mean(np.asarray(wfs_opd[0])[supp_exit] * mode[supp_exit])))
            self.assertLess(overlap, 1e-19)
        np.testing.assert_allclose(wfs_opd[0], np.flipud(true_ote_ent), rtol=1e-12, atol=1e-19)

        # Verify exact complex phasor match between camino (opd_phase_sign=-1 -> Flip(0))
        # and amigo (Flip(0) -> DynamicClearPupil(wfs_opd=...)), and confirm -wfs_opd FAILS!
        wf_camino = dl.Wavefront(lam, n, diam).add_opd(-jnp.asarray(true_ote_ent))
        wf_camino_exit = dl.Flip(0)(wf_camino)

        pupil_pos = DynamicClearPupil(
            npixels=n, pad_factor=1.0, oversample=2, normalise=False, wfs_opd=wfs_opd
        )
        pupil_neg = DynamicClearPupil(
            npixels=n, pad_factor=1.0, oversample=2, normalise=False, wfs_opd=-wfs_opd
        )
        mask = pupil_pos.calc_mask()

        wf_amigo_pos = pupil_pos(dl.Flip(0)(dl.Wavefront(lam, n, diam)))
        wf_amigo_neg = pupil_neg(dl.Flip(0)(dl.Wavefront(lam, n, diam)))

        ref_phasor = np.asarray((wf_camino_exit * mask).phasor)
        np.testing.assert_allclose(
            wf_amigo_pos.phasor,
            ref_phasor,
            rtol=1e-13,
            atol=1e-14,
        )
        peak_amp = float(np.max(np.abs(ref_phasor)))
        rel_wrong_sign_err = float(
            np.max(np.abs(np.asarray(wf_amigo_neg.phasor) - ref_phasor)) / peak_amp
        )
        self.assertGreater(rel_wrong_sign_err, 0.1)

        # Verify mask-normalised 2x upsampling preserves flat segment piston without 50% edge droop
        n_lo = 48
        coords_lo = np.asarray(dlu.pixel_coords(n_lo, diam))
        patch_lo = (np.abs(coords_lo[0] - 0.6) < 0.7) & (np.abs(coords_lo[1] + 0.5) < 0.7)
        flat_ent_lo = np.where(patch_lo, 50e-9, 0.0)
        upsampled = np.asarray(
            prepare_camino_wfs_opd(
                flat_ent_lo, npixels=n, diameter=diam, support=patch_lo, project_z1_z4=False
            )[0]
        )
        nonzero_vals = upsampled[upsampled > 0]
        np.testing.assert_allclose(nonzero_vals, 50e-9, rtol=1e-12, atol=1e-19)

        # Verify frozen padded wfs + orthonormal [zernike, ncpa, fourier] + AMIOptics integration
        wfs_padded = prepare_camino_wfs_opd(
            camino_raw_ent,
            sensing_si_opd_ent=sensing_si_ent,
            npixels=n,
            ote_diameter=diam,
            pad_factor=CLEARP_DEFAULT_PAD_FACTOR,
            support=supp_ent,
            project_z1_z4=True,
        )
        # Outer padded ring of wfs_padded must be strictly zero
        self.assertEqual(float(np.max(np.abs(np.asarray(wfs_padded[0, :6, :])))), 0.0)
        self.assertEqual(float(np.max(np.abs(np.asarray(wfs_padded[0, -6:, :])))), 0.0)
        self.assertEqual(float(np.max(np.abs(np.asarray(wfs_padded[0, :, :6])))), 0.0)
        self.assertEqual(float(np.max(np.abs(np.asarray(wfs_padded[0, :, -6:])))), 0.0)

        pupil_ncpa = StaticClearPupil(
            npixels=n,
            oversample=2,
            opds="standard",
            fourier_modes=6,
            wfs_opd=wfs_padded,
            include_ncpa=True,
            ncpa_zernikes=tuple(range(11, 23)),
            ncpa_sharing=(),
            include_segment_ptt=False,
        )
        self.assertIn("wfs", pupil_ncpa.opds)
        self.assertNotIn("wfs_coeffs", dict(pupil_ncpa.alias))
        self.assertNotIn("wfs_coeffs", dict(pupil_ncpa.opd_sharing))
        self.assertEqual(dict(pupil_ncpa.opd_sharing)["ncpa_coeffs"], ())
        self.assertEqual(pupil_ncpa.get("ncpa_coeffs").shape, (12,))

        # Joint Gram matrix across [zernike (6), ncpa (12), fourier (14)] must be exact identity
        metric = np.asarray(pupil_metric(pupil_ncpa.sparse_apertures() ** 2))[0]
        all_modes = []
        base_zero = np.asarray(pupil_ncpa.calc_aberrations())
        np.testing.assert_allclose(base_zero, wfs_padded[0], atol=1e-19)
        for alias_name in ("zernike_coeffs", "ncpa_coeffs", "fourier_coeffs"):
            vec = pupil_ncpa.get(alias_name)
            for idx in range(len(vec)):
                unit = jnp.zeros_like(vec).at[idx].set(1.0)
                aberr = np.asarray(pupil_ncpa.set(alias_name, unit).calc_aberrations())
                delta_m = aberr - base_zero
                all_modes.append(delta_m)
        all_modes = np.stack(all_modes)
        gram = np.einsum("aij,bij,ij->ab", all_modes, all_modes, metric) / 1e-18
        np.testing.assert_allclose(gram, np.eye(len(all_modes)), atol=1e-10)

        # build_clearp_optics automatically tracks padded diameter and ncpa_coeffs in opd_fits
        optics_ncpa = build_clearp_optics(
            pupil_mask=pupil_ncpa,
            nwavels=2,
            filters=["F430M", "F480M"],
            psf_npixels=24,
            oversample=2,
        )
        self.assertAlmostEqual(optics_ncpa.diameter, pupil_ncpa.diameter)
        self.assertIn("ncpa_coeffs", optics_ncpa.opd_fits)
        opt_480 = optics_ncpa.for_filter("F480M")
        wavels, weights = opt_480.filters["F480M"]
        psf = np.asarray(opt_480.propagate(wavels, weights=weights))
        self.assertEqual(psf.shape, (48, 48))
        self.assertTrue(np.all(np.isfinite(psf)))

    def test_padded_default_grid_prevents_array_edge_clipping_and_preserves_psf_scale(self):
        n = 192
        pupil_default = DynamicClearPupil(npixels=n, oversample=2)
        self.assertAlmostEqual(pupil_default.pad_factor, 1.2)
        self.assertAlmostEqual(
            pupil_default.diameter, 1.2 * JWST_CIRCUMSCRIBED_DIAMETER, places=10
        )

        # Unpadded (pad_factor=1.0) DOES clip the sheared CLEARP PAR stop at the array border:
        par_unpadded = np.asarray(
            DynamicClearPupil(npixels=n, pad_factor=1.0, outer_stop="circular").calc_par_mask()
        )
        self.assertGreater(float(par_unpadded[:, -1].max()), 0.9)
        self.assertGreater(float(par_unpadded[0, :].max()), 0.9)

        # Default padded grid (pad_factor=1.2) keeps an all-zero border on all 4 sides for OTE,
        # nominal-shear CLEARP (tricontagon & circular), 4% extreme shear, and shifted OTE:
        def max_border(arr, w=8):
            return float(
                max(
                    arr[:w, :].max(),
                    arr[-w:, :].max(),
                    arr[:, :w].max(),
                    arr[:, -w:].max(),
                )
            )

        self.assertEqual(max_border(np.asarray(pupil_default.calc_ote_mask())), 0.0)
        self.assertEqual(max_border(np.asarray(pupil_default.calc_par_mask())), 0.0)
        self.assertEqual(max_border(np.asarray(pupil_default.calc_mask())), 0.0)

        par_circ_pad = np.asarray(
            DynamicClearPupil(npixels=n, outer_stop="circular", oversample=2).calc_par_mask()
        )
        self.assertEqual(max_border(par_circ_pad), 0.0)

        par_large_shear = np.asarray(
            DynamicClearPupil(
                npixels=n, shift=(0.264, -0.264), outer_stop="tricontagon", oversample=2
            ).calc_par_mask()
        )
        self.assertEqual(max_border(par_large_shear, w=4), 0.0)

        ote_shifted = np.asarray(
            DynamicClearPupil(
                ote=OTEPrimary(shift=(-0.1605, 0.0931)), npixels=n, oversample=2
            ).calc_ote_mask()
        )
        self.assertEqual(max_border(ote_shifted, w=6), 0.0)

        # Exact physical PSF invariance when matching pupil pixel pitch (160 @ 1.0x == 192 @ 1.2x)
        p_unpad = StaticClearPupil(npixels=160, pad_factor=1.0, oversample=2, opds=None)
        p_pad = StaticClearPupil(npixels=192, pad_factor=1.2, oversample=2, opds=None)
        # Keep opds empty dict so AMIOptics doesn't rebuild standard_opds on p_unpad/p_pad
        p_unpad = p_unpad.set("opds", {})
        p_pad = p_pad.set("opds", {})
        opt_unpad = build_clearp_optics(
            pupil_mask=p_unpad, nwavels=2, filters=["F430M"], psf_npixels=24, oversample=2
        ).for_filter("F430M")
        opt_pad = build_clearp_optics(
            pupil_mask=p_pad, nwavels=2, filters=["F430M"], psf_npixels=24, oversample=2
        ).for_filter("F430M")
        wavs, wts = opt_pad.filters["F430M"]
        psf_unpad = np.asarray(opt_unpad.propagate(wavs, weights=wts))
        psf_pad = np.asarray(opt_pad.propagate(wavs, weights=wts))
        np.testing.assert_allclose(psf_pad, psf_unpad, rtol=1e-12, atol=1e-14)

    def test_opus_review_fixes_x_parity_freeze_ote_and_portable_save_load(self):
        n = 80
        diam = JWST_CIRCUMSCRIBED_DIAMETER
        lam = 4.3e-6

        # 1. X-asymmetric + Y-asymmetric focal-plane intensity check against camino's MFT/LCT
        pupil_ref = DynamicClearPupil(
            npixels=n, pad_factor=1.0, oversample=2, normalise=True
        )
        supp_exit = np.asarray(pupil_ref.ote.segment_supports(n, diameter=diam, ote_diameter=diam))
        supp_ent_all = np.flip(supp_exit.any(axis=0), axis=0)
        # Segment C2-10 sits at +X = +2.286 m, Y = 0 (index 13), breaking x -> -x mirror symmetry!
        c2_10_ent = np.flipud(supp_exit[13])
        coords_ent = np.asarray(dlu.pixel_coords(n, diam))
        z_raw = dlu.zernike_basis(list(range(1, 11)), coords_ent, 1.005 * diam)
        z_ent = np.asarray(z_raw) * np.sqrt(supp_ent_all.sum())
        # Strong horizontal coma (Z8, index 7) + vertical coma (Z7, index 6) + C2-10 step
        raw_asym = np.where(
            supp_ent_all,
            220e-9 * z_ent[7] - 140e-9 * z_ent[6] + 190e-9 * z_ent[9] + 310e-9 * c2_10_ent,
            0.0,
        )
        c14, *_ = np.linalg.lstsq(z_ent[:4, supp_ent_all].T, raw_asym[supp_ent_all], rcond=None)
        asym_ent = np.where(
            supp_ent_all, raw_asym - np.tensordot(c14, z_ent[:4], axes=1), 0.0
        )

        wfs_amigo = prepare_camino_wfs_opd(
            asym_ent,
            npixels=n,
            ote_diameter=diam,
            pad_factor=1.0,
            support=supp_ent_all,
            project_z1_z4=False,
        )
        mask_exit = np.asarray(pupil_ref.calc_mask())

        # Exact camino pupil_field + abcdlux_patch MFT (alpha = -2*pi / (lam * f), defocus = 0)
        ps_rad = dlu.arcsec2rad(0.065524085 / 2)
        ps_m = 18e-6 / 2
        fl = ps_m / ps_rad
        u_camino = mask_exit.astype(np.complex128)
        u_camino = u_camino / np.linalg.norm(u_camino)
        u_camino = u_camino * np.exp(-1j * (2.0 * np.pi / lam) * np.flipud(asym_ent))
        x_in = np.asarray(dlu.nd_coords(n, diam / n))
        x_out = np.asarray(dlu.nd_coords(32, ps_m))
        dx_in = diam / n
        alpha = -2.0 * np.pi / (lam * fl)
        k1d = np.exp(1j * alpha * (x_out[:, None] * x_in[None, :])) * dx_in
        u_img_camino = (k1d @ (u_camino @ k1d.T)) * (1.0 / (1j * lam * fl)) * (ps_m / dx_in)
        psf_camino = np.abs(u_img_camino) ** 2

        p_amigo = DynamicClearPupil(
            npixels=n, pad_factor=1.0, oversample=2, normalise=True, wfs_opd=wfs_amigo
        ).set("opds", {"wfs": wfs_amigo})
        opt_amigo = AMIOptics(
            nwavels=1,
            filters=["F430M"],
            wf_npixels=n,
            diameter=diam,
            psf_npixels=16,
            oversample=2,
            psf_upsample=1,
            defocus=0.0,
            pupil_mask=p_amigo,
        ).for_filter("F430M")
        psf_amigo = np.asarray(opt_amigo.propagate_mono(lam))
        np.testing.assert_allclose(psf_amigo, psf_camino, rtol=1e-11, atol=1e-13)

        # Confirm that rot180 (wrong X-parity) visibly mirrors the asymmetric coma tail & fails!
        wfs_rot180 = jnp.asarray(np.rot90(asym_ent, 2))[None]
        p_rot180 = p_amigo.set("opds", {"wfs": wfs_rot180})
        psf_rot180 = np.asarray(opt_amigo.set("pupil_mask", p_rot180).propagate_mono(lam))
        x_parity_rel_err = np.linalg.norm(psf_rot180 - psf_camino) / np.linalg.norm(psf_camino)
        self.assertGreater(float(x_parity_rel_err), 0.15)

        # 2. freeze_ote() matches full DynamicClearPupil and differentiates PAR rotation cleanly
        dyn_full = DynamicClearPupil(npixels=64, oversample=2, rotation=2.1)
        dyn_frozen = dyn_full.freeze_ote()
        np.testing.assert_allclose(dyn_frozen.calc_mask(), dyn_full.calc_mask(), atol=1e-6)
        ramp_1d = jnp.linspace(0.5, 1.5, 64)
        g_rot = float(
            jax.grad(lambda r: jnp.sum(dyn_frozen.set("rotation", r).calc_mask() * ramp_1d))(2.1)
        )
        self.assertTrue(np.isfinite(g_rot) and abs(g_rot) > 1e-5)

        # 3. orthogonalise_ptt=True + shifted/rotated OTE + portable save/load round-trip
        dyn_pose = DynamicClearPupil(
            ote=OTEPrimary(shift=(0.04, -0.03), rotation=1.2),
            npixels=64,
            oversample=2,
        )
        stat_ortho = StaticClearPupil(
            aperture=dyn_pose,
        )
        stat_ortho = clearp_standard_opds(
            stat_ortho,
            fourier_modes=9,
            include_ncpa=True,
            include_segment_ptt=True,
            orthogonalise_ptt=True,
            wfs_opd=jnp.ones((1, 64, 64)) * 12e-9,
        )
        self.assertEqual(stat_ortho.ote_shift, (0.04, -0.03))
        self.assertAlmostEqual(stat_ortho.ote_rotation, 1.2)

        # Check cross-orthogonality between zernike, ncpa, ptt, and fourier simultaneously!
        metric = np.asarray(pupil_metric(stat_ortho.sparse_apertures() ** 2))[0]
        base0 = np.asarray(stat_ortho.calc_aberrations())
        sample_modes = []
        for alias_name in ("zernike_coeffs", "ncpa_coeffs", "ptt_coeffs", "fourier_coeffs"):
            vec = stat_ortho.get(alias_name)
            for idx in range(min(3, len(vec))):
                u = jnp.zeros_like(vec).at[idx].set(1.0)
                sample_modes.append(
                    np.asarray(stat_ortho.set(alias_name, u).calc_aberrations()) - base0
                )
        sample_modes = np.stack(sample_modes)
        gram4 = np.einsum("aij,bij,ij->ab", sample_modes, sample_modes, metric) / 1e-18
        np.testing.assert_allclose(gram4, np.eye(len(sample_modes)), atol=1e-9)

        # Set nonzero coefficients and verify portable .npz round-trip without pickle
        populated = stat_ortho.set(
            ["zernike_coeffs", "ncpa_coeffs", "fourier_coeffs", "ptt_coeffs"],
            [
                jnp.arange(1.0, 7.0),
                -0.5 * jnp.arange(1.0, 13.0),
                0.2 * jnp.ones_like(stat_ortho.get("fourier_coeffs")),
                -0.3 * jnp.ones_like(stat_ortho.get("ptt_coeffs")),
            ],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = os.path.join(tmpdir, "clearp_cal.npz")
            save_clearp_opds(npz_path, populated)
            reloaded = load_clearp_opds(npz_path)
        self.assertEqual(reloaded.ote_shift, populated.ote_shift)
        self.assertAlmostEqual(reloaded.ote_rotation, populated.ote_rotation)
        self.assertEqual(reloaded.opd_sharing, populated.opd_sharing)
        np.testing.assert_allclose(reloaded.transmission, populated.transmission, atol=1e-15)
        np.testing.assert_allclose(
            reloaded.calc_aberrations(), populated.calc_aberrations(), rtol=1e-13, atol=1e-18
        )
