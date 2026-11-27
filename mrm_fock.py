# the functions
#   "wigner"
#   "displacement"
#   "laguerre"
#   "stable_beamsplitter" (as "beamsplitter")
# are borrowed and/or modified from MrMustard
# MrMustard copyright 2022 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np


def wigner(rho, extent=10, points=200, hbar=2):
    """
    modified from mrmustard.physics.wigner._wigner_discretized_iterative
    calculate the wigner function from a Fock space density matrix
    """

    cutoff = np.shape(rho)[0]

    vec = np.linspace(-extent, extent, points)

    Q, P = np.meshgrid(vec, vec)
    A = (Q + P * 1.0j) / (2 * np.sqrt(hbar / 2))

    Wlist = np.array([np.zeros(np.shape(A), dtype=complex) for k in range(cutoff)])

    # Wigner function for |0><0|
    Wlist[0] = np.exp(-2.0 * np.abs(A) ** 2) / np.pi

    # W = rho(0,0)W(|0><0|)
    W = np.real(rho[0, 0]) * np.real(Wlist[0])

    for n in range(1, cutoff):
        Wlist[n] = (2.0 * A * Wlist[n - 1]) / np.sqrt(n)
        W += 2 * np.real(rho[0, n] * Wlist[n])

    for m in range(1, cutoff):
        temp = np.copy(Wlist[m])
        # Wlist[m] = Wigner function for |m><m|
        Wlist[m] = (2 * np.conj(A) * temp - np.sqrt(m) * Wlist[m - 1]) / np.sqrt(m)

        # W += rho(m,m)W(|m><m|)
        W += np.real(rho[m, m] * Wlist[m])

        for n in range(m + 1, cutoff):
            temp2 = (2 * A * Wlist[n - 1] - np.sqrt(m) * temp) / np.sqrt(n)
            temp = np.copy(Wlist[n])
            # Wlist[n] = Wigner function for |m><n|
            Wlist[n] = temp2

            # W += rho(m,n)W(|m><n|) + rho(n,m)W(|n><m|)
            W += 2 * np.real(rho[m, n] * Wlist[n])

    return W / (hbar)


def displacement(cutoff, alpha, dtype=np.complex128):
    r"""Calculates the matrix elements of the displacement gate using a recurrence relation.
    Uses the log of the matrix elements to avoid numerical issues and then takes the exponential.

    Args:
        cutoffs (tuple[int, int]): Fock ladder output-input cutoffs
        alpha (complex): displacement magnitude and angle
        dtype (data type): Specifies the data type used for the calculation

    Returns:
        array[complex]: matrix representing the displacement operation.
    """
    cutoffs = (cutoff,) * 2

    r = np.abs(alpha)
    phi = np.angle(alpha)
    N, M = cutoffs
    flipped = False
    if N < M:
        N, M = M, N
        flipped = True

    D = np.zeros((N, M), dtype=dtype)
    rng = np.arange(max(*cutoffs))
    rng[0] = 1
    log_k_fac = np.cumsum(np.log(rng))
    for n_minus_m in range(N):
        m_max = min(M, N - n_minus_m)
        logL = np.log(laguerre(r**2.0, m_max, n_minus_m))
        for m in range(m_max):
            n = n_minus_m + m
            sign = 2 * (not (flipped and n > m and n_minus_m % 2)) - 1
            conj = 2 * (not (flipped and n > m)) - 1
            D[n, m] = sign * np.exp(
                +0.5 * (log_k_fac[m] - log_k_fac[n])
                + n_minus_m * np.log(r)
                - (r**2.0) / 2.0
                + conj * 1j * phi * n_minus_m
                + logL[m],
            )
            if n < M:
                D[m, n] = (-1.0) ** n_minus_m * np.conj(D[n, m])
    return D if not flipped else np.transpose(D)


def laguerre(x, N, alpha, dtype=np.complex128):  # pragma: no cover
    r"""Returns the N first generalized Laguerre polynomials evaluated at x.

    Args:
        x (float): point at which to evaluate the polynomials
        N (int): maximum Laguerre polynomial to calculate
        alpha (float): continuous parameter for the generalized Laguerre polynomials
    """
    L = np.zeros(N, dtype=dtype)
    L[0] = 1.0
    if N > 1:
        for m in range(N - 1):
            L[m + 1] = ((2 * m + 1 + alpha - x) * L[m] - (m + alpha) * L[m - 1]) / (
                m + 1
            )
    return L


SQRT = np.sqrt(np.arange(100000))


def beamsplitter(shape, theta, phi):  # pragma: no cover  # noqa: C901
    r"""
    Stable implementation of the Fock representation of the beamsplitter.
    It is numerically stable up to arbitrary cutoffs.
    The shape order is (out_0, out_1, in_0, in_1), assuming it acts on modes 0 and 1.

    Args:
        shape (tuple[int, int, int, int]): shape of the Fock representation
        theta (float): beamsplitter angle
        phi (float): beamsplitter phase

    Returns:
        array (ComplexTensor): The Fock representation of the gate
    """
    ct = np.cos(theta)
    st = np.sin(theta) * np.exp(1j * phi)
    stc = np.conj(st)

    M, N, P, Q = shape
    G = np.zeros(shape, dtype=np.complex128)
    G[0, 0, 0, 0] = 1.0 + 0.0j

    # rank 3
    for m in range(M):
        for n in range(min(N, P - m)):
            p = m + n
            val = 0
            pivots = 0
            if m > 0:  # pivot at (m-1, n, p, 0)
                val += ct * SQRT[p] / SQRT[m] * G[m - 1, n, p - 1, 0]
                pivots += 1
            if n > 0:  # pivot at (m, n-1, p, 0)
                val += st * SQRT[p] / SQRT[n] * G[m, n - 1, p - 1, 0]
                pivots += 1
            if p > 0:  # pivot at (m, n, p-1, 0)
                val += (
                    ct * SQRT[m] / SQRT[p] * G[m - 1, n, p - 1, 0]
                    + st * SQRT[n] / SQRT[p] * G[m, n - 1, p - 1, 0]
                )
                pivots += 1
            if m > 0 or n > 0 or p > 0:
                G[m, n, p, 0] = val / pivots

    # rank 4
    for m in range(M):
        for n in range(N):
            for p in range(max(0, m + n - Q), min(P, m + n)):
                q = m + n - p
                if 0 < q < Q:
                    val = 0
                    pivots = 0
                    if m > 0:
                        val += (
                            ct * SQRT[p] / SQRT[m] * G[m - 1, n, p - 1, q]
                            - stc * SQRT[q] / SQRT[m] * G[m - 1, n, p, q - 1]
                        )
                        pivots += 1
                    if n > 0:
                        val += (
                            st * SQRT[p] / SQRT[n] * G[m, n - 1, p - 1, q]
                            + ct * SQRT[q] / SQRT[n] * G[m, n - 1, p, q - 1]
                        )
                        pivots += 1
                    if p > 0:
                        val += (
                            ct * SQRT[m] / SQRT[p] * G[m - 1, n, p - 1, q]
                            + st * SQRT[n] / SQRT[p] * G[m, n - 1, p - 1, q]
                        )
                        pivots += 1
                    if q > 0:
                        val += (
                            -stc * SQRT[m] / SQRT[q] * G[m - 1, n, p, q - 1]
                            + ct * SQRT[n] / SQRT[q] * G[m, n - 1, p, q - 1]
                        )
                        pivots += 1
                    if m > 0 or n > 0 or p > 0 or q > 0:
                        G[m, n, p, q] = val / pivots
    return G


def kerr(cutoff, kappa, matrix=True):
    """
    Args:
        cutoff (int): fock cutoff
        kappa (float): Kerr parameter, K(kappa) = exp(-i * pi * kappa * n^2)
        matrix (bool): whether to return the values along the diagonal of a matrix (True) or as a vector
    """
    n = np.arange(cutoff)
    if matrix:
        return np.diag(np.exp(-1j * np.pi * kappa * n**2))
    else:
        return np.exp(-1j * np.pi * kappa * n**2)


def contract(A, B):
    """
    apply operator A to B
    """
    return np.tensordot(A, B, axes=2)


def twomode_fidelity(A, B):
    """
    fidelity of A to B
    """
    return np.abs(contract(A.conj(), B)) ** 2
