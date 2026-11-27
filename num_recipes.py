"""
specialised functions for investigating the generation of
particular states using numerical maths
"""

import numpy as np
from scipy.special import factorial

from utils import *
from numerics import *

"""
q-component cat states
"""


# def kerr_dft_cat()


def kerr_dft_cat_phase(q, p=1):
    """
    produces the phases and coefficients for the output of the Kerr-DFT scheme
    where q modes of K(-1/q)|alpha> are input and all modes are returned

    Args:
        q (int): number of desired components
    Returns:
        (dft_k_phase, k_coeff_prod): tuple of two 1D arrays of equal length
    """

    # coefficients and phases from Kerr gate of K(-p/q)
    k_coeff = kerr_coefficients(p, q)
    k_phase = kerr_rotations(q)

    # cartesian products of these values
    k_coeff_cprod = cartesian_product(*([k_coeff] * q))
    k_coeff_prod = np.prod(k_coeff_cprod, axis=1)
    k_phase_cprod = cartesian_product(*([k_phase] * q))

    # DFT matrix
    dft_q = dft_numpy(q)
    # phases after DFT applied
    dft_k_phase = (dft_q @ k_phase_cprod.T).T

    return (dft_k_phase, k_coeff_prod)


def vacuum_measurement_alpha(state, q, alpha, remove_zero_coeff, tol=10):
    """
    from an input set of single-mode phases and coefficients (state), make the associated
    vacuum measurements under the assumption that total itensity is preserved in each term

    Args:
        state (tuple): (phases, coefficients) tuple of two 1D arrays of equal length
        q (int): number of desired components, original number of modes
        alpha (complex): amplitude of initial coherent states
        remove_zero_coeff (bool): remove amplitudes with coefficient zero (below tolerance)
        tol (int): number of decimals of tolerance in term collecting and zero coefficient calcs
    Returns:
        (amplitudes, coeff_measured): amplitudes and updated coefficients

    """

    intensity = q * abs(alpha) ** 2

    amplitudes = alpha * state[0]
    coefficients = state[1]

    intensity_remainder = intensity - np.abs(amplitudes) ** 2

    amps_measured = np.exp(-0.5 * intensity_remainder)

    coeff_measured = amps_measured * coefficients

    if remove_zero_coeff:
        above_tol = np.where(np.abs(coeff_measured) > 10 ** (-tol))
        coeff_measured = coeff_measured[above_tol]
        amplitudes = amplitudes[above_tol]

    return (amplitudes, coeff_measured)


def kerr_dft_cat(
    q, alpha, p=1, m=0, collect_like_amps=False, remove_zero_coeff=False, tol=10
):
    """
    produces the amplitudes and coefficients for the output of the Kerr-DFT scheme
    where q modes of K(-1/q)|alpha> are input and all modes but mode m measured as vacuum

    Args:
        q (int): number of desired components
        alpha (complex): amplitude of initial coherent states
        m (int): mode remaining after measurement
        collect_like_amps (bool): collect like (up to tolerance) amplitudes
        remove_zero_coeff (bool): remove amplitudes with coefficient zero (below tolerance)
        tol (int): number of decimals of tolerance in term collecting and zero coefficient calcs
    """

    # phases after DFT applied with coefficients from cartesian from of K state input
    dft_k_phase, k_coeff_prod = kerr_dft_cat_phase(q, p)
    # can sub in amplitude at this point
    dft_k_amps = alpha * dft_k_phase

    # amplitudes and coefficients after measurement in all but last mode
    m_dft_k_state = vacuum_measurements((dft_k_amps, k_coeff_prod), m)

    if collect_like_amps:
        m_dft_k_state = collect_like_amplitudes(m_dft_k_state, tol, remove_zero_coeff)

    return m_dft_k_state


def kerr_U_cat(U, alpha, m=0, collect_like_amps=False, remove_zero_coeff=False, tol=10):
    """
    produces the amplitudes and coefficients for the output of the Kerr-DFT scheme
    where q modes of K(-1/q)|alpha> are input and all modes but mode m measured as vacuum

    Args:
        U (array): unitary of interferometer; dimension determines q
        alpha (complex): amplitude of initial coherent states
        m (int): mode remaining after measurement
        collect_like_amps (bool): collect like (up to tolerance) amplitudes
        remove_zero_coeff (bool): remove amplitudes with coefficient zero (below tolerance)
        tol (int): number of decimals of tolerance in term collecting and zero coefficient calcs
    """

    q = np.shape(U)[0]

    # coefficients and phases from Kerr gate of K(-1/q)
    k_coeff = kerr_coefficients(1, q)
    k_phase = kerr_rotations(q)

    # cartesian products of these values
    k_coeff_cprod = cartesian_product(*([k_coeff] * q))
    k_coeff_prod = np.prod(k_coeff_cprod, axis=1)
    k_phase_cprod = cartesian_product(*([k_phase] * q))

    # phases after U applied
    u_k_phase = (U @ k_phase_cprod.T).T
    # can sub in amplitude at this point
    u_k_amps = alpha * u_k_phase

    # amplitudes and coefficients after measurement in all but last mode
    m_u_k_state = vacuum_measurements((u_k_amps, k_coeff_prod), m)

    if collect_like_amps:
        m_u_k_state = collect_like_amplitudes(m_u_k_state, tol, remove_zero_coeff)

    return m_u_k_state


"""
cat-encoded Bell states
"""


def preprojection_bell_phases(L, Phi, T=1):
    """
    Bell cat generation prior to any projections
    does not include amplitude

    Args:
        L (int): loss-correcting order of cat encoding
        Phi (bool): whether to produce Phi or Psi
    Returns:
        cat (array): phases of Bell state before measurement
    """
    if not L % 2:
        raise Exception("L must be odd")

    q = 2 * (L + 1)
    qq = (L + 1) // 2
    # q-component cat phases
    resource_cat_phases = q_phases(q)

    Udft = dft_numpy(2)

    #
    # mode structure:
    # |[rc] [0]*qq [rc] [0]*qq [0]>
    # final vacuum mode for damping
    phases = cartesian_product(resource_cat_phases, resource_cat_phases)
    # all modes of vacuum inserted
    phases = np.insert(phases, (1,), [[0] * qq], axis=1)
    phases = np.insert(phases, (qq + 2,), [[0] * (qq + 1)], axis=1)

    phases = phases.T

    # calc and apply unitaries
    # extending them from U
    for m in range(qq):
        # first mode set
        bm0 = (0, 1 + m)
        Ue = extend_unitary_2x2(Udft, bm0, L + 4)
        phases = Ue @ phases

        # second mode set
        bm1 = (qq + 1, qq + 2 + m)
        Ue = extend_unitary_2x2(Udft, bm1, L + 4)
        phases = Ue @ phases

    # phase shifts on second mode set
    for r in range(1, qq):
        R = np.exp(np.pi * 1j * r / qq)
        phases[qq + 2 + r, :] *= R

    # mix mode sets
    for m in range(qq):
        mm = (1 + m, 1 + m + 1 + qq)
        Ue = extend_unitary_2x2(Udft, mm, L + 4)
        phases = Ue @ phases

    # rotation to apply if Phi is desired
    if Phi:
        P = np.exp(np.pi * 1j / (L + 1))
        phases[qq + 1, :] *= P

    # final beamsplitter of first mode into vacuum with T
    R = (1 - T**2) ** 0.5
    Udamping = np.array([[T, R], [R, -T]])
    Ue = extend_unitary_2x2(Udamping, (0, L + 3), L + 4)
    phases = Ue @ phases

    return phases.T


def bell_gen(alpha, phases, n_, tolerance=None, norm=None):
    """
    measurements performed on the output of preprojection_bell_phases()
    using amplitude alpha and photon measurements n_
    """

    L = int(phases.shape[1] - 4)
    # q = int(np.shape(phases)[1] - 3)
    q = 2 * (L + 1)
    qq = (L + 1) // 2

    q_norm = q_component_cat_norm(q, alpha)

    amplitudes = phases * alpha

    modes_bell = amplitudes[:, (0, qq + 1)]
    modes_measured = np.delete(amplitudes, (0, qq + 1), axis=1)

    coefficients = (
        np.prod(
            np.exp(-0.5 * np.abs(modes_measured) ** 2)
            * modes_measured**n_
            / factorial(n_) ** 0.5,
            axis=1,
        )
        / q_norm
    )

    state = (modes_bell, coefficients)

    if tolerance:
        state = remove_zero_coeff(state, tolerance)

    return state


def kd_state(p, q, beta_):
    """
    state generated by m stages of Kerr and displacement where K_j = K(-p/q) and m = len(beta_) -1

    Args:
        p (int): numerator of Kerr gates
        q (int): denominator of Kerr gates
        beta_ (list): displacements (complex) to be applied, first to vacuum
    Returns:
        f_a (array): array of amplitudes
        f_c (array): array of coefficients
    """

    # beta_[0] is the initial coherent state amplitude
    m = len(beta_) - 1

    k_r = list(kerr_rotations(q))
    k_c = list(kerr_coefficients(p, q))

    # cartesian product of all rotations, plus no rotation at end (final displacement m+1 is not rotated)
    k_r_cp = np.full((q**m, m + 1), 1, dtype=complex)
    k_r_cp[:, :-1] = cartesian_product(*(k_r,) * m)
    # must account for rotations affecting past displacements via cumulative product
    k_r_cp = np.flip(np.cumprod(np.flip(k_r_cp), axis=1))

    # associated coefficients, plus coeff 1 at end
    k_c_cp = np.full((q**m, m + 1), 1, dtype=complex)
    k_c_cp[:, :-1] = cartesian_product(*(k_c,) * m)

    # rotate all displacements (last not rotated)
    r_d = k_r_cp * beta_
    # cumulative sum of displacements
    r_d_csum = np.cumsum(r_d, axis=1)

    # calculate coefficients picked up from displacements
    d_c = np.full((q**m, m + 1), 1, dtype=complex)
    beta_alpha_star = r_d[:, 1:] * r_d_csum[:, :-1].conj()
    d_c[:, 1:] = np.exp(1j * beta_alpha_star.imag)

    # final amplitudes
    f_a = r_d_csum[:, -1]
    # final coefficients, displacement coeff times Kerr coeff
    f_c = np.prod(d_c * k_c_cp, axis=1)

    return (f_a, f_c)
