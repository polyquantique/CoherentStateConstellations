"""
a set of functions + a class using Sympy to compute the effects of various operations on coherent state constellations
"""

from itertools import product

import sympy as sp
import numpy as np


# TODO:
#   Add proper docstrings to all the methods and functions


def kerr_decomp_amplitudes_sympy(p, q, alpha):
    """
    generate the amplitudes for a coherent states of amplitude 'alpha' after Kerr gate K(p/q)
    """
    return [sp.exp(-2 * sp.pi * sp.I * sp.Integer(j) / q) * alpha for j in range(q)]


def kerr_decomp_phases_sympy(p, q):
    """
    generate the phases for the decomposition of the Kerr gate K(-p/q)
    """
    return [sp.exp(-2 * sp.pi * sp.I * sp.Integer(j) / q) for j in range(q)]


def kerr_decomp_coefficients_sympy(p, q):
    """
    SymPy version of the Kerr gate, K(p/q), decomposition coefficients with
    fully exact arithmetic (no rounding or float approximations).
    """

    # Ensure p, q are exact SymPy integers
    p = sp.Integer(p)
    q = sp.Integer(q)

    # Exact shift term (kept as rational)
    shift_term = sp.Rational((p * q) % 2, p)

    # Build the q x q matrix with exact arithmetic
    q_jn = sp.Matrix(
        [
            [
                sp.exp(sp.I * 2 * sp.pi * sp.Integer(j_val) * sp.Integer(n_val) / q)
                * sp.exp(
                    -sp.I
                    * sp.pi
                    * p
                    * sp.Integer(n_val)
                    * (sp.Integer(n_val) - shift_term)
                    / q
                )
                / q  # exact division
                for n_val in range(q)
            ]
            for j_val in range(q)
        ]
    )

    # Sum over n (axis=1)
    q_j = [sp.simplify(sum(row)) for row in q_jn.tolist()]

    return q_j


class Feline:
    def __init__(self, coeff, amps):
        # check that coeff and amps have appropriate shapes
        try:
            # check whether coefficients are nested lists
            len(coeff[0])
            # if they are then coeff and amps are not distributed
            distributed = False
            # check whether shapes match
            if [len(c) for c in coeff] != [len(a) for a in amps]:
                raise Exception("shapes of coeff and amps do not match")
        except:
            if [len(a) for a in amps] != [len(amps[0])] * len(amps):
                raise Exception("number of amplitudes in each mode is unequal")
            if len(coeff) != len(amps[0]):
                raise Exception("coeff cannot be mapped to amps")
            distributed = True

        if distributed:
            self.coefficients = sp.Matrix(coeff)
            # amps must always be defined with the first index as mode
            self.amplitudes = sp.Matrix(amps)
        else:
            lengths = map(len, coeff)
            indices = [range(i) for i in lengths]
            self.coefficients = sp.Matrix(
                [
                    # sp.simplify(sp.prod([coeff[ind][val] for ind, val in enumerate(p)]))
                    # simplifying here made it very slow to re-define states from another
                    #   like Feline([state.coefficients], [state.amplitudes])
                    sp.prod([coeff[ind][val] for ind, val in enumerate(p)])
                    for p in product(*indices)
                ]
            )
            self.amplitudes = sp.Matrix(
                [
                    [amps[ind][val] for ind, val in enumerate(p)]
                    for p in product(*indices)
                ]
            ).T
        self.dim = len(self.coefficients)
        # self.num_modes = len(coeff)
        self.num_modes = sp.shape(self.amplitudes)[0]

        # make amplitudes and coefficients immutable
        self.coefficients = sp.ImmutableMatrix(self.coefficients)
        self.amplitudes = sp.ImmutableMatrix(self.amplitudes)

    def update(self):
        """
        update dim and num_modes
        restore immutability
        """
        self.dim = len(self.coefficients)
        # self.num_modes = len(coeff)
        self.num_modes = sp.shape(self.amplitudes)[0]

        # make amplitudes and coefficients immutable
        self.coefficients = sp.ImmutableMatrix(self.coefficients)
        self.amplitudes = sp.ImmutableMatrix(self.amplitudes)

    def simplify(self):
        """
        run Sympy simplify on amplitudes and coefficients
        """
        # using simplify leads to immutability
        self.amplitudes = sp.simplify(self.amplitudes)
        self.coefficients = sp.simplify(self.coefficients)

    def subs(self, target, replacement):
        """
        sympy .subs() applied to amplitudes and coefficients simultaneously
        """

        self.amplitudes = self.amplitudes.subs(target, replacement)
        self.coefficients = self.coefficients.subs(target, replacement)

    def evalf(self):
        """
        sympy .evalf() applied to amplitudes and coefficients simultaneously
        """

        self.amplitudes = self.amplitudes.evalf()
        self.coefficients = self.coefficients.evalf()

    def apply_unitary(self, U, modes=()):
        """
        apply the unitary, U, to the specified modes
        if modes is unspecified, apply to all modes
        """

        if len(modes) > 1:
            dim = sp.shape(U)[0]
            if len(modes) != dim:
                raise Exception("number of modes of state and unitary do not match")

            Ue = sp.eye(self.num_modes)
            for i in range(dim):
                for j in range(dim):
                    m_i = modes[i]
                    m_j = modes[j]

                    Ue[m_i, m_j] = U[i, j]

        elif len(modes):
            Ue = sp.eye(self.num_modes)
            Ue[modes[0], modes[0]] = U

        else:
            # check that number of modes match
            if self.num_modes != U.shape[0]:
                raise Exception("number of modes of state and unitary do not match")

            Ue = U

        self.amplitudes = Ue.T @ self.amplitudes

        self.update()

    def apply_displacement(self, D, mode, take_im=False):
        """
        displace amplitudes in mode by D
        """

        # use original amplitudes
        a_prod = D * sp.conjugate(self.amplitudes[mode, :].T)
        # equivalent but potentially useful for simplification
        if take_im:
            exp_a_prod = sp.im(a_prod).applyfunc(sp.exp)
        else:
            exp_a_prod = ((a_prod - sp.conjugate(a_prod)) / 2).applyfunc(sp.exp)

        new_c = sp.matrix_multiply_elementwise(self.coefficients, exp_a_prod)

        self.coefficients = new_c

        # matrix of displacements to add to amplitudes
        D_matrix = sp.zeros(self.num_modes, self.dim)
        D_matrix[mode, :] = sp.Matrix(1, self.dim, [D] * self.dim)

        # update amplitudes
        new_a = self.amplitudes + D_matrix

        self.amplitudes = new_a

        self.update()

    def apply_kerr(self, p, q, mode):
        """
        apply the Kerr gate K(-q/p) to mode
        """
        k_r = kerr_decomp_phases_sympy(p, q)  # first is always R(0)
        k_c = kerr_decomp_coefficients_sympy(p, q)

        num_modes = self.num_modes
        dim = self.dim

        new_a = sp.zeros(num_modes, q * dim)
        new_c = sp.zeros(q * dim, 1)

        # new amplitudes
        # first rotation is always R(0)
        new_a[:, :dim] = self.amplitudes
        for j in range(1, q):
            new_a[:, (j * dim) : ((j + 1) * dim)] = self.amplitudes
            # rotated modes
            new_a[mode, (j * dim) : ((j + 1) * dim)] = k_r[j] * self.amplitudes[mode, :]

        # new coefficients
        for j in range(q):
            new_c[(j * dim) : ((j + 1) * dim), :] = k_c[j] * self.coefficients

        self.amplitudes = new_a
        self.coefficients = new_c

        self.update()

    def project_mode_on_fock(self, fock_val, mode):
        poisson = (
            lambda x: sp.exp(-(sp.Abs(x) ** 2) / 2)
            * (x**fock_val)
            / sp.sqrt(sp.factorial(fock_val))
        )
        self.coefficients = sp.Matrix(
            [
                val * poisson(self.amplitudes[mode, ind])
                for ind, val in enumerate(self.coefficients)
            ]
        )
        # remove measured mode
        new_a = self.amplitudes.row_del(mode)
        self.amplitudes = new_a
        # update mode number
        # self.num_modes = sp.shape(self.amplitudes)[0]
        self.update()

    def collect_like_terms(self):
        """
        collect like terms of a coherent state superposition
        update cat.amplitudes and cat.coefficients accordingly
        """

        amplitudes = self.amplitudes
        coefficients = self.coefficients

        alike_terms = []
        # loop through unique pairs of amplitudes, noting alike values
        for s1 in range(len(coefficients)):
            second_index = []
            # avoid repeats by counting second index from last+1
            for s2 in range(s1, len(coefficients)):
                alike_terms_flat = [i for a_t in alike_terms for i in a_t]
                # if the second index already appears in the list of alike terms, do not save it
                alike = amplitudes[:, s1] == amplitudes[:, s2]
                if (s2 not in alike_terms_flat) and alike:
                    second_index += [s2]
            alike_terms += [second_index]

        num_terms = sum([bool(a_t) for a_t in alike_terms])

        unique_amplitudes = sp.zeros(self.num_modes, num_terms)
        new_coefficients = []
        u = 0
        for a_t in alike_terms:
            if len(a_t):
                # first index of a sublist of alike_terms will indicate a unique amplitude
                unique_amplitudes[:, u] = amplitudes[:, a_t[0]]
                coeff = 0
                # subsequent indices used to update coefficient
                for i in a_t:
                    coeff += coefficients[i]
                new_coefficients += [coeff]
                u += 1

        self.amplitudes = unique_amplitudes
        self.coefficients = sp.Matrix(new_coefficients)

        self.update()

    def collect_like_terms_num(self, tol):
        """
        collect like terms of a coherent state superposition
        update cat.amplitudes and cat.coefficients accordingly
        but numerically, up to a tolerance
        """

        amplitudes = self.amplitudes
        coefficients = self.coefficients

        a_num = np.asarray(amplitudes, dtype=complex).round(tol)
        c_num = np.asarray(coefficients)

        unique_amplitudes = []
        new_coefficients = []

        # loop through unique amplitudes
        for u_amp in np.unique(a_num):
            # find indices of amplitudes equal to current unique amplitude
            where = np.where(a_num == u_amp)

            coeff_sum = np.sum(c_num.T[where])

            unique_amplitudes += [u_amp]
            new_coefficients += [coeff_sum]

        self.amplitudes = sp.Matrix(unique_amplitudes).T
        self.coefficients = sp.Matrix(new_coefficients)

        self.update()

    def remove_zero_coeff(self):
        """
        remove terms associated with coefficients of zero
        """
        self.simplify()

        orig_a = self.amplitudes
        orig_c = self.coefficients

        new_a = sp.Matrix([])
        new_c = sp.Matrix([])
        j = 0
        for i, c in enumerate(orig_c):
            if c != 0:
                new_a = new_a.col_insert(j, orig_a[:, i])
                new_c = new_c.row_insert(j, orig_c[i, :])
                j += 1

        self.amplitudes = new_a
        self.coefficients = new_c

        self.update()

    def display_state(self):
        """
        a function to display the coefficients and amplitudes of a Feline
        Args:
            cat (Feline): state with amplitudes and coefficients
        """

        num_modes = self.num_modes
        dim = self.dim

        display = sp.zeros(dim + 1, num_modes + 1)
        # coefficients
        display[1:, 0] = self.coefficients
        # amplitudes
        display[1:, 1:] = self.amplitudes.T
        # headers
        # coefficients
        display[0, 0] = sp.symbols("c")
        # amplitudes_{mode}
        display[0, 1:] = sp.Matrix([[sp.symbols(f"a_{i}") for i in range(num_modes)]])

        return display

    def overlap(self, state):
        """
        calculate the overlap between self and state
        """

        c0 = self.coefficients
        a0 = self.amplitudes

        c1 = state.coefficients
        a1 = state.amplitudes

        dim0 = self.dim
        dim1 = state.dim

        if (self.num_modes > 1) or (state.num_modes > 1):
            raise Exception(
                "states are multimode; overlap is currently only implemeted for single-mode states"
            )

        # overlaps = sp.zeros(dim0 * dim1, 1)
        overlap = 0
        # coefficient_products = sp.zeros(dim0 * dim1, 1)

        # extend amplitudes and coefficients
        # c0_ = sp.zeros(dim0 * dim1, 1)

        k = 0
        for i in range(dim0):
            for j in range(dim1):

                a0_a1_star = a0[i] * sp.conjugate(a1[j])
                c = c0[i] * sp.conjugate(c1[j])
                # o = sp.exp(- sp.Rational(1,2) * (sp.Abs(a0[i]) ** 2 + sp.Abs(a1[j]) ** 2 + sp.conjugate(a1[j]) * a0[i]))
                # co = c * o
                o = sp.exp(
                    sp.Rational(1, 2)
                    * (
                        a0_a1_star
                        - sp.conjugate(a0_a1_star)
                        - sp.Abs(a1[j] - a0[i]) ** 2
                    )
                )
                # overlaps[k] = o + sp.conjugate(co)
                overlap += c * o

                k += 1

        # return sum(overlaps)
        return overlap

    def norm(self):
        """
        norm of self
        lazily double-counting
        """

        return sp.sqrt(self.overlap(self))


def q_component_cat(q, amplitude="alpha"):
    """
    list of q cat components
    """

    amplitude_ = sp.symbols(amplitude)

    q_cat = [
        sp.exp(sp.Integer(2) * sp.I * sp.pi * sp.Rational(sp.Integer(m), sp.Integer(q)))
        * amplitude_
        for m in range(q)
    ]

    return q_cat


def dft_sympy(N, inv=False):
    """
    Calculate the DFT matrix of size N
    or its inverse
    """
    M = sp.Matrix(
        [
            [
                sp.exp(
                    (-1) ** (not inv)
                    * 2
                    * sp.pi
                    * sp.I
                    * sp.Integer(k)
                    * sp.Integer(n)
                    / N
                )
                for n in range(N)
            ]
            for k in range(N)
        ]
    ) / sp.sqrt(N)
    return M
