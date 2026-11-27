"""
specialised functions for investigating the generation of
particular states using symbolic maths
"""

import sympy as sp
from symbolics import *


"""
q-component cat states
"""


def cat_gen_preproj(q, p=1):
    """
    cat generation recipe without photon-measurement
    Args:
        q (int): parameter of Kerr gate, K(-1/q), and number of modes
    """
    alpha = sp.symbols("alpha")
    coeff = kerr_decomp_coefficients_sympy(p, q)
    amps = kerr_decomp_amplitudes_sympy(p, q, alpha)

    cat = Feline([coeff] * q, [amps] * q)

    U = dft_sympy(q)
    cat.apply_unitary(U)

    cat.collect_like_terms()
    cat.simplify()

    return cat


def cat_gen(q, p=1, m=0):
    """
    Args:
        q (int): parameter of Kerr gate, K(-1/q), and number of modes
        m (int): the heralded mode (mode not measured)
    """

    cat = cat_gen_preproj(q, p)

    # all modes but the one to measure
    m_ = [qi for qi in range(q)]
    del m_[m]
    m_.reverse()

    for mi in m_:
        cat.project_mode_on_fock(0, mi)

    cat.simplify()
    cat.collect_like_terms()
    cat.remove_zero_coeff()

    return cat


"""
cat-encoded Bell states
"""


def bell_cat_preproj(L, Phi):
    """
    for now this isn't properly normalised

    Args:
        L (int): loss-correcting order of cat encoding
        Phi (bool): whether to produce Phi or Psi
    Returns:
        cat_bell (Feline): Bell state before measurement
    """
    if not L % 2:
        raise Exception("L must be odd")

    q = 2 * (L + 1)
    qq = (L + 1) // 2
    # perfect cat
    # this normalisation isn't right
    # but makes the output easier to read
    qcat_amps = q_component_cat(q, "gamma")
    cat_resource = Feline([1] * q, [qcat_amps])

    # set up Bell state generation
    all_coeffs = (
        [cat_resource.coefficients]
        + [[1]] * qq
        + [cat_resource.coefficients]
        + [[1]] * qq
    )
    all_amps = (
        [cat_resource.amplitudes] + [[0]] * qq + [cat_resource.amplitudes] + [[0]] * qq
    )

    cat_bell = Feline(all_coeffs, all_amps)

    U = dft_sympy(2)

    # prepare
    for m in range(qq):
        # first mode set
        bm0 = (0, 1 + m)
        cat_bell.apply_unitary(U, bm0)
        # second mode set
        bm1 = (qq + 1, qq + 2 + m)
        cat_bell.apply_unitary(U, bm1)

    if Phi:
        P = sp.exp(sp.pi * sp.I * sp.Rational(1, (L + 1)))
        cat_bell.apply_unitary(P, (1 + qq,))

    # phase shifts on second mode set
    for r in range(1, qq):
        Rm = ((r, qq), qq + 2 + r)
        R = sp.exp(sp.pi * sp.I * sp.Rational(*Rm[0]))
        cat_bell.apply_unitary(R, (Rm[1],))

    # mix mode sets
    for m in range(qq):
        mm = (1 + m, 1 + m + 1 + qq)
        cat_bell.apply_unitary(U, mm)

    cat_bell.collect_like_terms()

    cat_bell.remove_zero_coeff()

    cat_bell.simplify()

    return cat_bell


def bell_cat(L, n, Phi):
    """
    for now this isn't properly normalised

    Args:
        L (int): loss-correcting order of cat encoding
        n (tuple/int): photon-number measurements; if an int, then the same measurement is made on every mode
        Phi (bool): whether to produce Phi or Psi
    Returns:
        cat_bell (Feline): Bell state
    """
    if not L % 2:
        raise Exception("L must be odd")

    if isinstance(n, tuple):
        if len(n) != L + 1:
            raise Exception(
                "photon-number measurements do not match number of modes to measure; len(n) = {0} != {1}".format(
                    len(n), L + 1
                )
            )
        else:
            nm = n
    else:
        nm = (n,) * (L + 1)

    qq = (L + 1) // 2

    cat_bell = bell_cat_preproj(L, Phi)

    # measure non-Bell modes
    # last mode set
    for i in range(qq):
        cat_bell.project_mode_on_fock(nm[qq + i], 2 + qq)
    # first mode set
    for i in range(qq):
        cat_bell.project_mode_on_fock(nm[i], 1)

    cat_bell.collect_like_terms()

    cat_bell.remove_zero_coeff()

    cat_bell.simplify()

    return cat_bell


def damped_bell_cat(T, L, n, Phi, nv=0):
    """
    cat-encoded Bell state with damping applied to first mode
    via BS into vacuum mode and vacuum measurement on said mode

    Args:
        T (float): transmission coefficient (degree of damping) to damp first mode
        L (int): loss-correcting order of cat encoding
        n (tuple/int): photon-number measurements; if an int, then the same measurement is made on every mode
        Phi (bool): whether to produce Phi or Psi
        nv (int): what to measure on mode init to vacuum (must be 0 for desired effects)
    Returns:
        cat (Feline): Bell state
    """

    q = 2 * (L + 1)
    qq = (L + 1) // 2

    cat_bell = bell_cat(qq, n, Phi)

    R = sp.sqrt(1 - T**2)

    Ud = sp.Matrix([[T, R], [R, -T]])

    # amplitudes and coefficients with vacuum mode
    cbv_amps = cat_bell.amplitudes.row_insert(2, sp.Matrix([[0] * q**2 / 2])).tolist()
    cbv_coeffs = cat_bell.coefficients

    cat_bell_damped = Feline(cbv_coeffs, cbv_amps)

    # apply unitary between first and third (vacuum) modes
    cat_bell_damped.apply_unitary(Ud, (0, 2))
    # measure in the third mode
    cat_bell_damped.project_mode_on_fock(nv, 2)

    return cat_bell_damped


def kd_state(q, d_var, exact=True):
    """
    generate state Feline of len(d_var) stages of Kerr-displacement
    """

    state = Feline([1], [[d_var[0]]])

    for d in d_var[1:]:

        state.apply_kerr(-1, q, 0)
        state.apply_displacement(d, 0)

        if not exact:
            state.amplitudes = state.amplitudes.subs(d, 0)
            state.update()
            state.collect_like_terms()

    return state


def kd_state_post_approx(state, d_var, alpha, tol=3):
    """
    take a state Feline() and collect along the amplitudes
    using d_var = 0 only in amplitudes
    while keeping actual d_var in coefficients
    """

    state_ = Feline([state.coefficients], [state.amplitudes])
    state_.subs(d_var[0], alpha)

    for d in d_var[1:]:
        state_.amplitudes = state_.amplitudes.subs(d, 0)

    state_.update()
    state_.collect_like_terms_num(tol)

    return state_
