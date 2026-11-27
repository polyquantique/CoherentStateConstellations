"""
general numerical toolbox
"""

import numpy as np
from scipy.linalg import sqrtm, hadamard


def trace_distance(rho, sigma):
    """
    calculates the trace distance between two density matrices
    """
    return 0.5 * np.trace(sqrtm((rho - sigma).T.conj() @ (rho - sigma)))


def fidelity(rho, sigma):
    """
    calculates the fidelity of two density matrices
    """
    return np.trace(sqrtm(sqrtm(rho) @ sigma @ sqrtm(rho))) ** 2


def fidelity_ket(k1, k2):
    """
    calculates the fidelity of two pure fock states in ket form
    """
    return np.sum(np.abs(np.conj(k1) * k2)) ** 2


def recursive_poisson_sqrt_list(lmda, up_to):
    """
    a recurrence relation for the Poisson to aid numerical stability at high k and lmda
    slower than SciPy/math factorial, but more stable for high lmda and k

    f(lmda,k) = lmda**k / sqrt(k!)

    will output the sequence of f(lmda,k) up to k=up_to

    """

    p = [1]
    for k in range(1, up_to + 1):
        p += [(lmda / k**0.5) * p[k - 1]]

    return np.array(p)


def Fock_cutoff_calc(alpha, tolerance, limit=400):
    """
    calculates a Fock cutoff based on alpha and tolerance
    sets cutoff at n when cumulative values of

        alpha**n / sqrt(n!)

    are within 10**(-tolerance) of 1
    or if n equals limit

    Args:
        alpha (float): coherent state amplitude
        tolerance (int): cumulative tolerance threshold
        limit (int): maximum cutoff
    Returns:
        (int): Fock cutoff
    """

    value = [np.exp(-abs(alpha) ** 2 / 2)]
    total = value[0] ** 2
    n = 0
    while ((value[-1] / total > 10 ** (-tolerance)) or (n < abs(alpha) ** 2)) and (
        n < limit
    ):
        n += 1

        value += [value[-1] * abs(alpha) / n**0.5]

        total += value[-1] ** 2

    return n


def cartesian_product(*arrays):
    """
    returns the cartesian product of the supplied arrays (a, b, c, ...)
    """
    grids = np.meshgrid(*arrays, indexing="ij")
    return np.stack(grids, axis=-1).reshape(-1, len(arrays))


def extend_unitary_2x2(U, modes, dim):

    Ue = np.eye(dim, dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            m_i = modes[i]
            m_j = modes[j]

            Ue[m_i, m_j] = U[i, j]

    return Ue


def dft_numpy(N, b=0):
    """
    returns the DFT matrix of dimension N
    """
    return np.fft.fft(np.eye(N), norm="ortho")


def hadamard_(q):
    return hadamard(q) / q**0.5


def fock_ket2dm(ket):
    return np.outer(ket, ket.conj())
