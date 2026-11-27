"""
a set of numerical functions to compute the effects of various operations on coherent state constellations
"""

import numpy as np
import sympy as sp
from utils import recursive_poisson_sqrt_list, Fock_cutoff_calc

"""
coherent state superposition functions
"""


def Fock_coherent_state(alpha, cutoff=100):
    """
    generates a rotated coherent state in Fock space for use in constructing cat states

    Args:
        alpha (float): coherent state amplitude/phase
        cutoff (int): highest photon number to define state to
    Returns:
        (array): coherent state in Fock space
    """
    # uses a recursive Poisson calc to deal with high cutoff values
    # useful to precalc and store values from this function because the recursive Poisson calc is slow
    coh = np.exp(-abs(alpha) ** 2 / 2) * np.array(
        recursive_poisson_sqrt_list(alpha, cutoff)
    )

    return coh


def Fock_coherent_state_constellation(amplitudes, coefficients, cutoff=100, rep="dm"):
    # def Fock_coherent_state_constellation(state, cutoff=100):
    """
    Fock space representation of a superposition of coherent states

    Args:
        amplitudes (list): coherent state amplitudes and phases
        coefficients (list): coefficients
        cutoff (int): maximum photon number
        rep (bool): whether to return a density matrix ("dm") or ket ("ket")
    """

    # amplitudes, coefficients = state

    if len(amplitudes) != len(coefficients):
        raise Exception("constellation and coefficient shapes incompatible")

    Fcs = []
    for c, alpha in enumerate(amplitudes):
        Fcs += [Fock_coherent_state(alpha, cutoff)]

    if rep == "dm":
        Fock_dm = np.zeros((cutoff + 1, cutoff + 1), dtype=np.complex128)
        for c1, alpha1 in enumerate(amplitudes):
            for c2, alpha2 in enumerate(amplitudes):
                Fock_dm += (
                    coefficients[c1]
                    * np.conj(coefficients[c2])
                    * np.outer(Fcs[c1], Fcs[c2].conj())
                )
        Fock_out = Fock_dm
    elif rep == "ket":
        Fock_ket = np.zeros((cutoff + 1), dtype=np.complex128)
        Fock_ket = np.sum(np.expand_dims(coefficients, 1) * np.array(Fcs), axis=0)
        Fock_out = Fock_ket
    else:
        raise Exception(f"'{rep}' is not a valid representation")

    return Fock_out


def remove_zero_coeff(state, tolerance=10):

    amps, coeff = state

    i_nonzero = []
    for i in range(len(coeff)):
        if abs(coeff[i]) <= 10 ** (-tolerance):
            pass
        else:
            i_nonzero += [i]

    i_nonzero = tuple(i_nonzero)

    return (
        amps[i_nonzero, :],
        coeff[
            i_nonzero,
        ],
    )


def collect_like_amplitudes(state, tolerance=10, remove_zero_coeff=False):
    """
    takes the (amplitudes, coefficients) and first
        find all amplitudes that are equal up to the specified tolerance
        take the sum of their coefficients
        return the updated (amplitudes, coefficients)

    Args:
        state (tuple): (amplitudes, coefficients)
        tolerance (int): numerical tolerance in decimals
        remove_zero_coeff (bool): remove amplitudes with coefficients below tolerance
    Returns
        (amplitudes, coefficients): tuple of 1D arrays of equal size

    """

    amplitudes = state[0].round(tolerance)
    coefficients = state[1]

    unique_amplitudes = []
    updated_coefficients = []

    # loop through unique amplitudes
    for u_amp in np.unique(amplitudes):
        # find indices of amplitudes equal to current unique amplitude
        where = np.where(amplitudes == u_amp)

        # coeff_sum = np.sum(coefficients[where]).round(tolerance)
        coeff_sum = np.sum(coefficients[where])

        # skip saving an amplitude if its coefficient is below the tolerance threshold
        # if (coeff_sum == 0) and (remove_zero_coeff):
        if (abs(coeff_sum) <= 10 ** (-tolerance)) and (remove_zero_coeff):
            # or should this tolerance be applied uniformly to all coefficients?
            pass
        else:
            unique_amplitudes += [u_amp]
            updated_coefficients += [coeff_sum]

    return (np.array(unique_amplitudes), np.array(updated_coefficients))


def coherent_superposition_fidelity(rho, sigma, m=1):
    """
    fidelity of two superpositions of coherent states
    calculated via coherent state overlaps

    Args:
        rho (tuple): (amplitudes, coefficients)
        sigma (tuple): (amplitudes, coefficients)
    Returns:
        fidelity of the states
    """

    # state 1
    # amplitudes
    alphas = rho[0]
    # state 2
    # amplitudes
    betas = sigma[0]

    try:
        r_modes = rho[0].shape[1]
        s_modes = sigma[0].shape[1]

        # check if they have an equivalent number of modes
        if r_modes != s_modes:

            ab = [alphas, betas]

            mode_diff = abs(r_modes - s_modes)

            # which state has fewer modes, alphas (0) or betas (1)
            x = s_modes == min([r_modes, s_modes])

            modes = (r_modes, s_modes)[x]

            for i in range(mode_diff):
                # add vacuum as missing modes
                ab[x] = np.insert(ab[x], modes + i, 0, axis=1)

            alphas, betas = ab
    except:
        pass

    # state 1
    alphas = np.expand_dims(alphas, axis=1)
    # coefficients
    alphas_c = np.expand_dims(rho[1], axis=1)

    # state 2
    betas = np.expand_dims(betas, axis=0)
    # coefficients
    betas_c = np.expand_dims(sigma[1], axis=0)

    # array shapes of two states have been made compatible via np.expand_dims()

    # coherent state overlap, Gerry & Knight, eqn. (3.61)
    overlaps = np.exp(
        -0.5 * (np.abs(alphas) ** 2 + np.abs(betas) ** 2) + (betas.conj() * alphas)
    )

    try:
        if overlaps.shape[2] > 1:
            overlaps = np.prod(overlaps, axis=2)
    except:
        pass

    coefficients = alphas_c * betas_c.conj()

    o_flat = overlaps.flatten()
    c_flat = coefficients.flatten()
    # overlaps times associated coefficients
    o_c = o_flat * c_flat

    # sum over all values
    if m:
        cs_fidelity = np.einsum("i,j->", o_c, o_c.conj()).real
    else:
        cs_fidelity = np.abs(np.sum(o_c)) ** 2

    return cs_fidelity


def coherent_superposition_norm(state):
    """
    calculate the norm of a superposition of coherent states
    """

    amplitudes = state[0]
    coefficients = state[1]

    # amplitudes, coefficients = state

    if len(amplitudes.shape) == 1:

        def sum_hc(val, c):
            return c * val + np.conj(c * val)

    else:

        def sum_hc(val, c):
            return c * np.prod(val) + np.conj(c * np.prod(val))

    if len(amplitudes) != len(coefficients):
        raise Exception("constellation and coefficient shapes incompatible")

    # contribution of 1 from each already-normalised pair of equal coherent state overlaps
    norm = np.sum(np.abs(coefficients) ** 2)
    # sum over unique pairs of coherent states
    for c1, coh1 in enumerate(amplitudes):
        for c2, coh2 in enumerate(amplitudes[:c1]):
            overlap = np.exp(
                0.5
                * (np.conj(coh1) * coh2 - coh1 * np.conj(coh2) - abs(coh1 - coh2) ** 2)
            )
            c = np.conj(coefficients[c1]) * coefficients[c2]
            # overlap plus that of its h.c. pair
            norm += sum_hc(overlap, c)

    return norm


def kerr_rotations(q):
    """
    Args:
        q (int): denominator of Kerr gate phase
    Returns:
        (list): the set of rotations
    """

    # the Kerr gate is decomposed into rotations
    k_rotations = np.fromfunction(lambda j: np.exp(-2j * np.pi * j / q), (q,))

    return k_rotations


# def Kerr_decomp_coefficients(p, q):
def kerr_coefficients(p, q):
    """
    decomposition coefficients of the Kerr gate K(p/q) = exp(-i pi (p/q) hat{n}^2)

    Args:
        p (int): numerator of Kerr gate phase
        q (int): denominator of Kerr gate phase
    Returns:
        (list): coefficients of each term in the Kerr gate decomposition
    """
    q_jn = (1 / q) * np.fromfunction(
        lambda j, n: np.exp(2j * np.pi * j * n / q)
        * np.exp(-1j * np.pi * p * n * (n - (p * q) % 2 / p) / q),
        (q, q),
    )

    q_j = np.sum(q_jn, axis=1)

    return q_j


def num_convert(amplitudes, coefficients, alpha):
    """
    convert from symbolc amplitudes and coefficients to numpy
    using subbed value of alpha
    """

    # find a way to do this without sympy
    np_sub_amplitudes = np.array(
        amplitudes.T.subs("alpha", alpha), dtype=np.complex128
    ).reshape(sp.shape(amplitudes)[1])

    np_sub_coefficients = np.array(
        coefficients.subs("alpha", alpha), dtype=np.complex128
    ).reshape(sp.shape(amplitudes)[1])

    return np_sub_amplitudes, np_sub_coefficients


"""
cat definitions
"""


def q_phases(q):
    """
    returns phases of a q-component cat

    Args:
        q (int): number of components in cat state
    Returns:
        phases (array)
    """

    phases = np.fromfunction(lambda k: np.exp(1j * 2 * np.pi * k / q), (q,))

    return phases


def q_component_cat_norm(q, alpha):
    """
    calculates the codeword normalisation in the Rx cat basis
    uses coherent state overlap from Gerry & Knight, eqn. (3.61)

    Args:
        q (int): number of components
        alpha (float): original coherent state amplitude; state will be prepared at (q**0.5 * alpha)
    Returns:
        (float): codeword norm, N = < 0_L | 0_L >
    """

    # norm calculated from overlaps
    norm = np.fromfunction(
        lambda j, k: np.exp(
            abs(alpha) ** 2 * (np.exp(1j * np.pi * 2 * (k - j) / q) - 1)
        ),
        (q, q),
    )

    return np.sum(norm, axis=(0, 1))


def q_component_cat(q, alpha, Z=0):
    """
    returns amplitudes and coefficients of a q-component cat of amplitude (q**0.5 * alpha)

    Args:
        q (int): number of components in cat state
        alpha (complex): amplitude of cat state = (q**0.5 * alpha)
        Z (int): 0 or 1, only has an effect for even q;
                 for 0 produces cat states with support starting on vacuum,
                 for 1 starting on q/2
                 (these are the Pauli Z eigenstates for an Rz-basis cat code)
    Returns:
        (tuple): (amplitudes, coefficients)
    """

    phases = np.fromfunction(lambda k: np.exp(1j * 2 * np.pi * k / q), (q,))
    norm = q_component_cat_norm(q, alpha)

    if (q % 2 - 1) and (Z):
        Z_coeff = np.array([1, -1] * int(q / 2))
    else:
        Z_coeff = 1

    return (alpha * phases, np.array([norm ** (-1 / 2)] * q) * Z_coeff)


"""
bell cats
"""


def bell_coherent_phases(L, Phi=True):
    """
    components of Phi or Psi Bell states for order L

    Args:
        L (int): order of cat
        Phi (bool): Phi (True) or Psi (False)
    Returns:
        array of amplitudes, cols as modes, rows as terms

    """

    c = L + 1

    cat0 = [np.exp(2j * np.pi * m / c) for m in range(c)]
    cat1 = [np.exp(2j * np.pi * (m + 0.5) / c) for m in range(c)]

    state = np.zeros((2 * c**2, 2), dtype=np.complex128)

    k = 0
    for i in range(c):
        for j in range(c):
            state[k, 0] = cat0[i]
            if Phi:
                state[k, 1] = cat0[j]
            else:
                state[k, 1] = cat1[j]

            state[k + int(c**2), 0] = cat1[i]
            if Phi:
                state[k + int(c**2), 1] = cat1[j]
            else:
                state[k + int(c**2), 1] = cat0[j]

            k += 1

    return state


def bell_fock_ket(alpha, phases, Z=0, cutoff=100):

    coeffs = np.array(
        [1] * (phases.shape[0] // 2) + [(-1) ** Z] * (phases.shape[0] // 2)
    )

    norm = coherent_superposition_norm((alpha * phases, coeffs))

    bell_fock = np.zeros((cutoff, cutoff), dtype=np.complex128)

    for b in range(len(phases)):
        phi0 = phases[b][0]
        phi1 = phases[b][1]

        bell_fock += np.tensordot(
            Fock_coherent_state(phi0 * alpha, cutoff - 1),
            Fock_coherent_state(phi1 * alpha, cutoff - 1),
            axes=0,
        )

    bell_fock /= norm**0.5

    return bell_fock
