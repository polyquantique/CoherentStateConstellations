"""
functions for testing numerics.py and num_recipes.py
"""

import pytest
import numpy as np

from numerics import *
from num_recipes import *
from utils import *


def relatively_close(val0, val1, rtol=10):
    return abs(val0 - val1) / min(np.abs((val0, val1))) < 10 ** (-rtol)


@pytest.mark.parametrize("alpha1", [0.5, 1, 4, 10])
@pytest.mark.parametrize("alpha2", [0.5, 1 + 1j, 10j])
@pytest.mark.parametrize("coeff2", [0.1, 1, 1 + 1j, 10])
def test_normalisation(alpha1, alpha2, coeff2, tolerance=10):
    """
    checking that coherent_superposition_norm and Fock_coherent_state_constellation lead to unit trace
    """
    amplitudes = np.array([alpha1, alpha2])
    coefficients = np.array([1, coeff2])

    state = (amplitudes, coefficients)

    norm = coherent_superposition_norm(state)

    cutoff = Fock_cutoff_calc(max(np.abs(amplitudes)), tolerance)

    csc_Fock = Fock_coherent_state_constellation(*state, cutoff)
    trace_normed = np.trace(csc_Fock) / norm
    test_trace = abs(1 - trace_normed) < 10 ** (-tolerance)

    assert test_trace


@pytest.mark.parametrize("alpha0", [0, 1, 4, 10])
@pytest.mark.parametrize("alpha1", [0, 1, 4, 10])
@pytest.mark.parametrize("phase", [np.exp(np.pi * 1j * i / 5) for i in range(2 * 5)])
def test_coherent_superposition_norm_exact(alpha0, alpha1, phase):
    a0 = alpha0
    a1 = phase * alpha1
    dummy_amps = np.array([[a0, a0], [a1, a1]])
    dummy_coeff = np.array([1, 1])
    dummy_state = (dummy_amps, dummy_coeff)

    mm_norm = coherent_superposition_norm(dummy_state)

    overlap_01 = np.exp(
        0.5 * (np.conj(a1) * (a0) - (a1) * np.conj(a0) - abs(a1 - a0) ** 2)
    )
    true_norm = 2 + (overlap_01**2 + np.conj(overlap_01) ** 2)

    assert relatively_close(mm_norm, true_norm)


@pytest.mark.parametrize("q0", [2, 3])
@pytest.mark.parametrize("q1", [2, 3])
@pytest.mark.parametrize("alpha0", [0, 1, 4, 10])
@pytest.mark.parametrize("alpha1", [0, 1, 4, 10])
def test_norm_calcs(q0, q1, alpha0, alpha1):
    """
    the norm of two modes of unentangled cat states should be the same as the product of their individual norms
    """
    double_cat_amps = cartesian_product(q_phases(q0) * alpha0, q_phases(q1) * alpha1)
    double_cat = (double_cat_amps, np.array([1] * (q0 * q1)))

    mm_norm = coherent_superposition_norm(double_cat)

    q_norm = q_component_cat_norm(q0, alpha0) * q_component_cat_norm(q1, alpha1)

    assert relatively_close(mm_norm, q_norm)


@pytest.mark.parametrize("qh", [1])
@pytest.mark.parametrize("alpha", [0, 0.1, 1, 10])
def test_total_bell_cat_prob(qh, alpha, tolerance=5):
    """
    total probability across all photon measurements should be 1
    """
    qh = 1
    Phi = True
    T = 1
    phases = preprojection_bell_phases(qh, Phi, T)

    max_n = Fock_cutoff_calc(alpha, tolerance)

    n_list = [i for i in range(max_n + 1)]
    n_all = cartesian_product(*(n_list,) * (2 * qh))

    prob_ = []
    for i, n_ in enumerate(n_all):

        state = bell_gen(alpha, phases, tuple(n_) + (0,), tolerance)
        prob_ += [coherent_superposition_norm(state).real]

    prob_ = np.array(prob_)

    assert relatively_close(np.sum(prob_), 1, rtol=tolerance)


@pytest.mark.parametrize("q", [1, 3, 8])
@pytest.mark.parametrize("alpha", [0.5, 1, 5])
@pytest.mark.parametrize("factor", [0.9, 1, 1.1])
def test_fidelity(q, alpha, factor, cutoff_tol=10, compare_tol=5):
    """
    compare fidelity calcs of cat states prepared at different amplitudes (controlled by 'factor')
        from coherent state overlaps
        from Fock density matrices
    """
    cutoff = Fock_cutoff_calc(max(alpha, alpha * factor), cutoff_tol)

    state1 = q_component_cat(q, alpha)
    state2 = q_component_cat(q, alpha * factor)

    state1_fock = Fock_coherent_state_constellation(*state1, cutoff)
    state2_fock = Fock_coherent_state_constellation(*state2, cutoff)

    f_coherent = coherent_superposition_fidelity(state1, state2)
    f_fock = fidelity(state1_fock, state2_fock)

    assert relatively_close(f_coherent, f_fock, compare_tol)


def test_kd_state_exact(rtol=5):
    """
    compare to exact expression where displacements do not contribute to coefficients
    """
    p = -1
    q = 2
    beta_ = [1, 1, 1 + 0j]

    kd = kd_state(p, q, beta_)
    kd = collect_like_amplitudes(kd)

    exact_amplitudes = np.array([3, 1, -1], dtype=complex)
    exact_coefficients = 0.5 * np.array(
        [np.exp(1j * np.pi / 2), 1 + np.exp(-1j * np.pi / 2), 1]
    )

    j_ = []
    coefficients_equal = []
    for i, e_a in enumerate(exact_amplitudes):

        j = np.where([relatively_close(kd_a, e_a) for kd_a in kd[0]])
        j_ += [j]

        coefficients_equal += [relatively_close(kd[1][j][0], exact_coefficients[i])]

    length = len(j_) == 3
    unique = len(np.unique(j_)) == 3
    equal = np.all(coefficients_equal)

    assert np.all([length, unique, equal])


# also need to test with complex displacements to check coefficients produced by displacement
