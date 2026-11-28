"""The transmit chain and the pulse generators of the design layer (``mrgym.design.hardware``, ``pulses``, ``tool``,
``rotation``) against calculations that share no code with them: the rotation a played pulse makes is the Bloch
equation, the amplifier law and the delayed gradient, the two tolerances of the flip-angle generator, the hard-pulse
floor, and the Bernstein-Szego slope of a train of hard sub-pulses."""
import math

import numpy as np
import pytest
import scipy.integrate

from mrgym.design import hardware, pulses, tool
from mrgym.design.units import RAD_PER_HZ_MS, RAD_PER_MT_M_MM_MS, RAD_PER_UT_MS


# ------------------------------------------------------------------------------------------------ physics
def _bloch_ode(b1, dt, g, z_mm, df_hz):
    """Magnetisation after the pulse from equilibrium by integrating dM/dt = w x M with a general-purpose solver,
    sample by sample (the field is constant during a sample). Shares nothing with ``rotation.rotate`` but the three
    unit factors. w is the right-handed rotation vector of the stated convention: its z component is the precession
    (a positive frequency gains positive phase, dMxy/dt = +i w_z Mxy), and B1 along +x turns Mz towards -y."""
    m = np.array([0.0, 0.0, 1.0])
    for b, d, gr in zip(b1, dt, g):
        w = np.array([RAD_PER_UT_MS * b.real, RAD_PER_UT_MS * b.imag, RAD_PER_MT_M_MM_MS * gr * z_mm + RAD_PER_HZ_MS * df_hz])
        m = scipy.integrate.solve_ivp(lambda t, y: np.cross(w, y), (0.0, d), m, rtol=1e-11, atol=1e-13).y[:, -1]
    return m[0] + 1j * m[1], m[2]


@pytest.mark.parametrize("chain", [hardware.IDEAL, hardware.Chain(0.8, 14.0, 0.0, 12.0), hardware.Chain(1.3, 11.0, 15.0, -30.0)])
def test_the_rotation_of_the_verifier_is_the_bloch_equation(chain):
    slr = pulses.slr_flip(60.0, 1.2, 5.0, 5.0, 2.0, 1.5)
    variable = pulses.verse(pulses.slr_flip(60.0, 0.6, 4.0, 5.0, 2.0, 1.5), 14.0, 32.0, 120.0)
    for pulse in (slr, variable):
        b1, dt, g = hardware.played(pulse, chain)
        for z in (0.0, 1.3, -2.6, 7.0):
            a, b = hardware.rotate(pulse, chain, np.array([z]), rephase=False)
            mxy, mz = _bloch_ode(b1, dt, g, z, chain.df_hz)
            assert abs(2 * np.conj(a[0]) * b[0] - mxy) < 2e-7 and abs(abs(a[0]) ** 2 - abs(b[0]) ** 2 - mz) < 2e-7
            assert abs(float(hardware.flip_deg(pulse, chain, z)) - math.degrees(math.acos(np.clip(mz, -1, 1)))) < 2e-5


def test_the_amplifier_law_and_the_delayed_gradient():
    assert hardware.amplifier(7.0, None) == 7.0
    for a, ratio in ((0.5, 0.99742), (0.8, 0.96194), (1.0, 2 ** (-1 / 6))):
        assert abs(float(hardware.amplifier(a * 15.0, 15.0)) / (a * 15.0) - ratio) < 1e-5
    x = np.linspace(0, 60, 200)
    assert np.all(np.diff(hardware.amplifier(x, 15.0)) > 0) and np.all(hardware.amplifier(x, 15.0) <= np.minimum(x, 15.0) + 1e-12)
    g, dt = np.array([1.0, 1.0, 5.0, 5.0, 2.0]), np.full(5, 0.01)
    assert np.array_equal(hardware.delayed_gradient(np.full(5, 3.0), dt, 40.0), np.full(5, 3.0))          # a constant gradient feels no delay
    assert np.allclose(hardware.delayed_gradient(g, dt, 10.0), [1.0, 1.0, 1.0, 5.0, 5.0])                # one whole sample late
    assert np.allclose(hardware.delayed_gradient(g, dt, 5.0), [1.0, 1.0, 3.0, 5.0, 3.5])                 # half a sample: the mean over each sample
    assert np.allclose(hardware.delayed_gradient(g, dt, -10.0), [1.0, 5.0, 5.0, 2.0, 2.0])               # early: the last value is held


@pytest.mark.parametrize("flip", [25.0, 60.0, 90.0])
def test_the_flip_angle_generator_keeps_its_two_tolerances(flip):
    p = pulses.slr_flip(flip, 1.5, 6.0, 5.0, tol_in_deg=0.03 * flip, max_out_deg=0.02 * flip)
    w = p.call["design"]["transition_fraction"]
    f = tool.figures(p, hardware.IDEAL, dict(thickness_mm=5.0, transition=w, extent_mm=25.0))
    assert flip * 0.97 - 0.004 * flip <= f["in_min_deg"] and f["in_max_deg"] <= flip * 1.03 + 0.004 * flip      # piecewise against hard pulses: 0.4 %
    assert f["out_max_deg"] <= 0.02 * flip * 1.02 and f["refocused"] > 0.99
    strong = tool.build(dict(kind="slr", flip_deg=flip / 2, duration_ms=1.5, tbw=6, thickness_mm=5, tol_in_deg=1, max_out_deg=1, amplitude=2.0))[0]
    weak = tool.build(dict(kind="slr", flip_deg=flip / 2, duration_ms=1.5, tbw=6, thickness_mm=5, tol_in_deg=1, max_out_deg=1))[0]
    assert abs(strong.flip_deg() - 2 * weak.flip_deg()) < 1e-9          # on resonance at the centre the angle is the amplitude


def test_no_pulse_turns_a_spin_further_than_the_floor_allows():
    rng = np.random.default_rng(5)
    z = np.linspace(-20, 20, 801)
    for k in range(30):
        n = int(rng.integers(20, 200))
        pts = rng.uniform(-20, 20, int(rng.integers(2, 20))) * np.exp(1j * rng.uniform(0, 2 * np.pi, 1))
        p = pulses.control_points(pts, n * 0.01, 4000.0, 5.0, interp="cubic")
        chain = hardware.Chain(float(rng.uniform(0.6, 1.6)), float(rng.uniform(8, 30)) if k % 2 else None, 0.0, float(rng.uniform(-50, 50)))
        most = float(np.radians(hardware.flip_deg(p, chain, z)).max())
        assert most <= RAD_PER_UT_MS * chain.tx_scale * p.peak_b1_ut * p.duration_ms * (1 + 1e-9)


def test_the_flip_angle_of_a_train_of_hard_pulses_changes_no_faster_than_its_length_allows():
    """docs/physics/design.md, "What was tried for a tighter bound": for n hard sub-pulses with the precession psi
    between them, |d theta / d psi| <= n - 1 (Bernstein-Szego on -cos theta). Checked on random trains; the bound
    it gives on the duration is looser than the hard-pulse floor, so no code uses it."""
    from mrgym.design import rotation
    from mrgym.design.units import HZ_PER_MT_M_MM
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(40):
        n = int(rng.integers(3, 40))
        b1 = rng.uniform(0, 400, n) * np.exp(1j * rng.uniform(0, 2 * np.pi, n))         # sub-pulses of up to 61 degrees, any phase
        g, dt = 10.0, 0.01
        psi = np.linspace(0, 2 * np.pi, 20001)                                          # one turn of the precession per sample
        z = psi / (2 * np.pi * HZ_PER_MT_M_MM * g * dt * 1e-3)
        theta = rotation.flip_angle(rotation.rotate(b1, dt, g, z, model="split")[1])
        slope = np.abs(np.diff(theta) / np.diff(psi)).max()
        worst = max(worst, slope / (n - 1))
        assert slope <= (n - 1) * (1 + 1e-6), (n, slope)
    assert 0.2 < worst <= 1.0
    # it is attained: two 90 degree sub-pulses give cos(theta) = -cos(psi), so theta = pi - psi and the slope is n - 1 = 1
    quarter = (np.pi / 2) / (RAD_PER_UT_MS * 0.01)
    psi = np.linspace(0.2, 2.9, 2001)
    theta = rotation.flip_angle(rotation.rotate(np.array([quarter, quarter]), 0.01, 10.0, psi / (2 * np.pi * HZ_PER_MT_M_MM * 10.0 * 0.01 * 1e-3), model="split")[1])
    assert np.allclose(theta, np.pi - psi, atol=1e-9)
