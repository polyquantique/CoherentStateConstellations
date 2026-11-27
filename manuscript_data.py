import numpy as np
import scipy as sp

from utils import Fock_cutoff_calc
from numerics import (
    coherent_superposition_norm,
    collect_like_amplitudes,
    q_component_cat,
    coherent_superposition_fidelity,
)
from num_recipes import (
    preprojection_bell_phases,
    bell_gen,
    kerr_dft_cat_phase,
    vacuum_measurement_alpha,
)

from numerics import (
    Fock_coherent_state_constellation,
    bell_fock_ket,
    bell_coherent_phases,
)
from num_recipes import kd_state

from mrm_fock import (
    wigner,
    kerr,
    displacement,
    beamsplitter,
    twomode_fidelity,
    contract,
)

from utils import fidelity_ket, fock_ket2dm


def save(fname, array):
    np.save("./data/" + fname, array)


"""
Kerr-displacement
optimised Kd(U) params
"""

# all
kd_params = np.load("./data/" + "kd_params.npy", allow_pickle=True)
# max values
params = [kd_params[0][4], kd_params[1][8], kd_params[2][12]]
# from scaled parameters
kd_params_s = np.load("./data/" + "kd_params_s.npy", allow_pickle=True)
# bell
kdu_params = np.load("./data/" + "kdu_params.npy", allow_pickle=True)
# bell alpha=3.2 case
kdu_params_a32 = np.load(
    "./data/" + "kdu_params_q4_a32_L20_F0986.npy", allow_pickle=True
)

# metadata
kd_params_meta = np.load("./data/" + "kd_params_meta.npy", allow_pickle=True)
kdu_params_meta = np.load("./data/" + "kdu_params_meta.npy", allow_pickle=True)

use_cached_data = False

if use_cached_data:

    F_opt = kd_params_meta[:, :, -1].astype(float)
    F_opt_bell = kdu_params_meta[:, :, -1].astype(float)


"""
Kerr-DFT
probability and fidelity of L-cat generation
"""

alpha_max_out = 8.5

q_max = 8
q_ = [q for q in range(4, q_max + 2, 2)]
alpha_points = int(alpha_max_out * 10)

norms = np.zeros((2, q_max - 1, alpha_points))
cat_fidelities = np.zeros((2, q_max - 1, alpha_points))

alphas = np.zeros((q_max - 1, alpha_points))

for i, q in enumerate(q_):

    # input amplitude amplitudes calculated via scaling factor
    alpha_max_in = alpha_max_out / q**0.5
    alphas_ = np.linspace(0.1, alpha_max_in, alpha_points)
    tolerance = 10

    norms0_ = []
    cat_fidelities0_ = []
    norms1_ = []
    cat_fidelities1_ = []

    KDFT_cat_phase = kerr_dft_cat_phase(q)
    # heralded phases for logical 0
    KDFT_cat_phase0 = collect_like_amplitudes(
        (KDFT_cat_phase[0][:, q - 1], KDFT_cat_phase[1]), tolerance, True
    )
    # heralded phases for logical 1
    KDFT_cat_phase1 = collect_like_amplitudes(
        (KDFT_cat_phase[0][:, q - 2], KDFT_cat_phase[1]), tolerance, True
    )

    for alpha in alphas_:

        # logical 0

        KDFT_cat0 = vacuum_measurement_alpha(KDFT_cat_phase0, q, alpha, True, tolerance)
        kdc_norm0 = coherent_superposition_norm(KDFT_cat0)
        # probability
        norms0_ += [kdc_norm0]
        # norming state
        KDFT_cat0_normed = (KDFT_cat0[0], KDFT_cat0[1] / kdc_norm0**0.5)
        # target state
        qcat0 = q_component_cat(q, alpha * q**0.5, 0)
        # fidelity
        cat_fidelities0_ += [coherent_superposition_fidelity(KDFT_cat0_normed, qcat0)]

        # logical 1

        KDFT_cat1 = vacuum_measurement_alpha(KDFT_cat_phase1, q, alpha, True, tolerance)
        kdc_norm1 = coherent_superposition_norm(KDFT_cat0)
        # probability
        norms1_ += [kdc_norm1]
        # norming state
        KDFT_cat1_normed = (KDFT_cat1[0], KDFT_cat1[1] / kdc_norm1**0.5)
        # target state
        qcat1 = q_component_cat(q, alpha * q**0.5, 1)
        # fidelity
        cat_fidelities1_ += [coherent_superposition_fidelity(KDFT_cat1_normed, qcat1)]

    norms[0, i] = np.array(norms0_).real
    cat_fidelities[0, i] = np.array(cat_fidelities0_).real

    norms[1, i] = np.array(norms1_).real
    cat_fidelities[1, i] = np.array(cat_fidelities1_).real

    alphas[i] = alphas_

save("kdft_probabilities.npy", norms.real)
save("kdft_fidelities.npy", cat_fidelities.real)

"""
probabilistic Bell cats
probability of Bell cat generation
"""

L_ = (1, 3)
alpha_out = np.linspace(0.1, 8.5, 85)
alpha_in = [alpha_out * 2 ** ((L + 1) / 4) for L in L_]

Phi = True
T = 1

tolerance = 10

prob_ = np.zeros((len(L_), len(alpha_out)), dtype=float)

for i, L in enumerate(L_):

    phases = preprojection_bell_phases(L, Phi, T)

    for j, alpha in enumerate(alpha_in[i]):

        max_n = Fock_cutoff_calc(alpha, tolerance)

        prob = 0
        for n in range(1, max_n + 1):

            n_ = (n,) * (L + 1) + (0,)
            state = bell_gen(alpha, phases, n_, tolerance)
            prob += coherent_superposition_norm(state).real

        prob_[i, j] = prob

save("pbell_probabilities.npy", prob_.real)

"""
Kerr-displacement
wigner functions and fringes for q=2, cats vs. Kerr state
"""

q = 2
alpha = 3
extent = 10

cutoff = Fock_cutoff_calc(alpha, 3)

twocat0 = q_component_cat(q, alpha, Z=0)
twocat0_f = Fock_coherent_state_constellation(*twocat0, cutoff, rep="ket")
twocat0_w = wigner(fock_ket2dm(twocat0_f), extent, 200, 2)

twocat1 = q_component_cat(q, alpha, Z=1)
twocat1_f = Fock_coherent_state_constellation(*twocat1, cutoff, rep="ket")
twocat1_w = wigner(fock_ket2dm(twocat1_f), extent, 200, 2)

kerrstate = kd_state(-1, q, [alpha, 0])
kerrstate_f = Fock_coherent_state_constellation(*kerrstate, cutoff, rep="ket")
kerrstate_w = wigner(fock_ket2dm(kerrstate_f), extent, 200, 2)

ims = (twocat0_w, kerrstate_w, twocat1_w)

save("kd_wigners3.npy", np.array(ims))

"""
Kerr-displacement
wigner function stages q=4
"""

alpha = 3.2
q = 4
d_ = list(params[0][0]) + list(params[0][1])
extent = 10

cutoff = Fock_cutoff_calc(alpha, 3)

target = q_component_cat(q, alpha)
target_f = Fock_coherent_state_constellation(*target, cutoff, rep="ket")
target_w = wigner(fock_ket2dm(target_f), extent, 200, 2)

state_F = []
state_w = []

for i in range(1, len(d_) + 1):
    d = d_[:i]

    state = kd_state(-1, q, [0] + d)
    state_f = Fock_coherent_state_constellation(*state, cutoff, rep="ket")
    state_F += [coherent_superposition_fidelity(state, target).real]
    state_w += [wigner(fock_ket2dm(state_f), extent, 200, 2)]

state_w += [target_w]

save("kd_wigners_stages.npy", np.array(state_w))
save("kd_wigners_stages_f.npy", np.array(state_F))

"""
Kerr-displacement
fidelities after single-stage DK
"""

alpha = 4
alpha = 6
q_ = (2, 4, 6, 8)
D_ = np.linspace(0.0, 0.5, 51)
tol = 3

F_ = np.zeros((len(q_), 2, len(D_)))

for i, q in enumerate(q_):
    for Z in (0, 1):
        target = q_component_cat(q, alpha, Z)
        for k, D in enumerate(D_):
            state = kd_state(1, q, [alpha, (-1) ** Z * D * 1j])
            F = coherent_superposition_fidelity(state, target)
            F_[i, Z, k] = float(F.real)

save("kd_m1_fidelities.npy", F_)

"""
Kerr-displacement
2-cat single-stage fidelities
"""
q = 2
alpha_ = (2, 4, 6, 8)
D_ = np.linspace(0.0, 0.5, 51)
tol = 3

Z = 0

F_ss = np.zeros((len(alpha_), len(D_)))

for j, alpha in enumerate(alpha_):
    target = q_component_cat(q, alpha, Z)
    for k, D in enumerate(D_):
        state = kd_state(1, q, [alpha, (-1) ** Z * D * 1j])
        F = coherent_superposition_fidelity(state, target)
        F_ss[j, k] = float(F.real)

save("kd_m1_q2_fidelities.npy", F_ss)

"""
Kerr-displacement
scaling parameters, Fock implementation
"""

q_ = (4, 6, 8)
alpha_i_ = (3.2, 4.7, 6.0)
tol = 3

alpha_n = 51

alpha_frac = np.linspace(0.5, 1.5, alpha_n)

F_ = np.zeros((len(q_), alpha_n))
F_noscale = np.zeros((len(q_), alpha_n))

for i in range(3):

    q = q_[i]
    Di = params[i][0]
    D_ = params[i][1]

    alpha_i = alpha_i_[i]

    for j, alpha_f in enumerate(alpha_frac):

        alpha_t = alpha_f * alpha_i

        cutoff = Fock_cutoff_calc(alpha_t, tol)

        K = kerr(cutoff, -1 / q, matrix=False)

        # initialise as vacuum
        vac = np.array([1 + 0j] + [0] * (cutoff - 1))

        target = q_component_cat(q, alpha_t)
        target_f = Fock_coherent_state_constellation(
            *target, cutoff=cutoff - 1, rep="ket"
        )

        Di_scaled = (alpha_t / alpha_i) * Di

        # with displacement scaling on subsequebt displacements

        D_scaled = (alpha_i / alpha_t) * D_

        alpha_f = displacement(cutoff, Di_scaled) @ vac

        state_f = np.copy(alpha_f)
        for D in D_scaled:
            # cheater calculation by only using diagonal of kerr
            state_f = displacement(cutoff, D) @ (K * state_f)

        F = fidelity_ket(state_f, target_f)
        F_[i, j] = F.real

        # without displacement scaling

        state_f = np.copy(alpha_f)
        for D in D_:
            # cheater calculation by only using diagonal of kerr
            state_f = displacement(cutoff, D) @ (K * state_f)

        F = fidelity_ket(state_f, target_f)
        F_noscale[i, j] = F.real

save("kd_dscaling_fidelities.npy", F_)
save("kd_nodscale_fidelities.npy", F_noscale)

"""
Kerr-displacement
fidelity of scaled params further optimised
"""

q_ = (4, 6, 8)
alpha_i_ = (3.2, 4.7, 6.0)
tol = 5

alpha_n = 6

alpha_frac = np.linspace(1, 1.5, alpha_n)

F_opt_scaled = np.zeros((len(q_), alpha_n))
F_d = np.zeros((len(q_), alpha_n))

for i in range(3):

    q = q_[i]
    Di = params[i][0]
    D_ = params[i][1]

    alpha_i = alpha_i_[i]

    for j, alpha_f in enumerate(alpha_frac):

        alpha_t = alpha_f * alpha_i

        cutoff = Fock_cutoff_calc(alpha_t, tol)

        K = kerr(cutoff, -1 / q, matrix=False)

        # initialise as vacuum
        vac = np.array([1 + 0j] + [0] * (cutoff - 1))

        target = q_component_cat(q, alpha_t)
        target_f = Fock_coherent_state_constellation(
            *target, cutoff=cutoff - 1, rep="ket"
        )

        Di_scaled = (alpha_t / alpha_i) * Di

        # with displacement scaling on subsequebt displacements

        D_scaled = (alpha_i / alpha_t) * D_

        alpha_f = displacement(cutoff, Di_scaled) @ vac

        state_f = np.copy(alpha_f)
        for D in D_scaled:
            # cheater calculation by only using diagonal of kerr
            state_f = displacement(cutoff, D) @ (K * state_f)

        F = fidelity_ket(state_f, target_f)
        F_d[i, j] = F.real

        # further optimised parameters

        p_opt = kd_params_s[i][j]
        Dio = p_opt[0]
        D_o = p_opt[1]

        alpha_f = displacement(cutoff, Dio) @ vac

        state_f = np.copy(alpha_f)
        for D in D_o:
            # cheater calculation by only using diagonal of kerr
            state_f = displacement(cutoff, D) @ (K * state_f)

        F = fidelity_ket(state_f, target_f)
        F_opt_scaled[i, j] = F.real

save("kd_dscaling_opt.npy", F_opt_scaled)
save("kd_dscaling_non.npy", F_d.real)

"""
Kerr-displacement
all opt results
"""

q_ = (4, 6, 8)
alpha_ = (3.2, 4.7, 6.0)
tol = 5

#if not use_cached_data:
#F_opt = np.zeros((3, 13))
F_opt = np.zeros((3, 15))

for i in range(3):

    q = q_[i]
    Di = params[i][0]
    D_ = params[i][1]

    alpha = alpha_[i]

    cutoff = Fock_cutoff_calc(alpha, tol)

    target = q_component_cat(q, alpha)
    target_f = Fock_coherent_state_constellation(
        *target, cutoff=cutoff - 1, rep="ket"
    )

    K = kerr(cutoff, -1 / q, matrix=False)

    #for j in range(13):
    for j in range(15):

        try:
            p = kd_params[i][j]
            #Di = p[0][0]
            Di = p[0]
            D_ = p[1]

            try:
                # if D_ has no len, make it a list of one element
                len(D_)
            except:
                D_ = [D_]
        except:
            break

        # initialise as vacuum
        vac = np.array([1 + 0j] + [0] * (cutoff - 1))

        # initial displacement

        alpha_f = displacement(cutoff, Di) @ vac

        state_f = np.copy(alpha_f)
        for D in D_:
            # cheater calculation by only using diagonal of kerr
            state_f = displacement(cutoff, D) @ (K * state_f)

        F = fidelity_ket(state_f, target_f)
        F_opt[i, j] = F.real

save("kd_fidelities.npy", F_opt)

"""
Kerr-displacement
fidelities at each stage
"""

alpha_ = (3.2, 4.7, 6.0)
q_ = (4, 6, 8)

tol = 3

F_stages = np.zeros((3, 13, 2))

for i in range(3):
    q = q_[i]
    alpha = alpha_[i]

    cutoff = Fock_cutoff_calc(alpha, tol)

    vac = np.array([1 + 0j] + [0] * (cutoff - 1))

    target = q_component_cat(q, alpha)
    target_f = Fock_coherent_state_constellation(*target, cutoff=cutoff - 1, rep="ket")

    alpha_f = displacement(cutoff, params[i][0]) @ vac

    state_f = np.copy(alpha_f)

    K = kerr(cutoff, -1 / q, matrix=False)

    for j in range(len(params[i][1])):
        D = params[i][1][j]
        # cheater calculation by only using diagonal of kerr
        state_f = K * state_f
        # fidelity after K
        F_stages[i, j, 0] = fidelity_ket(state_f, target_f)

        state_f = displacement(cutoff, D) @ state_f
        # fidelity after D
        F_stages[i, j, 1] = fidelity_ket(state_f, target_f)

save("kd_fidelities_stages.npy", F_stages)

"""
Kerr-displacement-U
all results
"""

tol = 8

if not use_cached_data:
    F_opt_bell = np.zeros((3, 31))

    alpha = 2.5

    for i in range(3):

        L = i + 1
        bell_phases = bell_coherent_phases(L, True)

        for j in range(31):

            try:
                params_ = kdu_params[i][j]
            except:
                break

            max_amplitude = max(
                np.abs(params_[0:2])
                + np.array([np.sum(d) for d in np.abs(params_[2:4])])
            )

            cutoff = Fock_cutoff_calc(max_amplitude, tol)

            bell_fock = bell_fock_ket(alpha, bell_phases, 0, cutoff)

            d0 = params_[0]
            d1 = params_[1]

            kappa = params_[5][0]

            L = len(params_[2])

            K = kerr(cutoff, kappa)
            K01 = np.einsum("ac,bd->abcd", K, K)

            D0i = displacement(cutoff, d0)
            D1i = displacement(cutoff, d1)

            vac = np.array([1 + 0j] + [0] * (cutoff - 1))

            state_f = np.tensordot(D0i @ vac, D1i @ vac, axes=0)

            for l in range(L):

                d0 = params_[2][l]
                d1 = params_[3][l]

                theta = params_[6][l]
                phi = params_[7][l]

                D0 = displacement(cutoff, d0)
                D1 = displacement(cutoff, d1)
                D01 = np.einsum("ac,bd->abcd", D0, D1)

                state_f = contract(D01, contract(K01, state_f))

                BS = beamsplitter((cutoff,) * 4, theta, phi)

                state_f = contract(BS, state_f)

            F_opt_bell[i, j] = twomode_fidelity(state_f, bell_fock)

save("kdu_fidelities.npy", F_opt_bell.real)

"""
Kerr-displacement-U
curve fitting
"""


def func(x, a, b, c, d, e):
    return 1 - 1 / (1 + a * x + b * x**2 + c * x**3 + d * x**4 + e * x**5)


m_max = np.shape(F_)[0]
stages_ = [i for i in range(1, m_max + 1)]

F_par = []
for i in range(3):
    F_ = F_opt_bell[i]
    F_p, F_cov = sp.optimize.curve_fit(
        func, stages_[:m_max], F_, maxfev=int(1e6), p0=(1,0,0,0,0), bounds=(0,np.inf)
    )
    F_par += [F_p]

save("kdu_curve_fit_params.npy", np.array(F_par, dtype=object))

"""
Kerr-displacement-U
displacement scaling, alpha=2.5
"""

params_ = kdu_params[0][19]

alpha_i = 3.2
alpha_i = 2.5

bell_phases = bell_coherent_phases(1, True)

alpha_n = 21

alpha_frac = np.linspace(0.5, 1.5, alpha_n)

L = len(params_[2])

tol = 8

max_cutoff = Fock_cutoff_calc(alpha_i * alpha_frac[-1], tol)

BS_preload = [
    beamsplitter((max_cutoff,) * 4, params_[6][l], params_[7][l]) for l in range(L)
]

kappa = params_[5][0]
K = kerr(max_cutoff, kappa)
K01_preload = np.einsum("ac,bd->abcd", K, K)

F_bell_scaled_25 = []
F_bell_25 = []

for i, a_f in enumerate(alpha_frac):

    alpha = alpha_i * a_f
    cutoff = Fock_cutoff_calc(alpha, tol)

    bell_fock = bell_fock_ket(alpha, bell_phases, 0, cutoff)

    d0 = params_[0] * a_f
    d1 = params_[1] * a_f

    D0i = displacement(cutoff, d0)
    D1i = displacement(cutoff, d1)

    vac = np.array([1 + 0j] + [0] * (cutoff - 1))

    state_f = np.tensordot(D0i @ vac, D1i @ vac, axes=0)
    state_f_ns = np.copy(state_f)

    for l in range(L):

        d0 = params_[2][l] / a_f
        d1 = params_[3][l] / a_f

        theta = params_[6][l]
        phi = params_[7][l]

        D0 = displacement(cutoff, d0)
        D1 = displacement(cutoff, d1)
        D01 = np.einsum("ac,bd->abcd", D0, D1)

        K01 = K01_preload[:cutoff, :cutoff, :cutoff, :cutoff]

        state_f = contract(D01, contract(K01, state_f))

        BS = BS_preload[l][:cutoff, :cutoff, :cutoff, :cutoff]

        state_f = contract(BS, state_f)

        # no scaling of displacements

        d0 = params_[2][l]
        d1 = params_[3][l]

        D0 = displacement(cutoff, d0)
        D1 = displacement(cutoff, d1)
        D01 = np.einsum("ac,bd->abcd", D0, D1)

        state_f_ns = contract(D01, contract(K01, state_f_ns))

        state_f_ns = contract(BS, state_f_ns)

    F_bell_scaled_25 += [twomode_fidelity(state_f, bell_fock)]
    F_bell_25 += [twomode_fidelity(state_f_ns, bell_fock)]

F_bell_scaled_25 = np.array(F_bell_scaled_25)
F_bell_25 = np.array(F_bell_25)

save("kd_dscaling_a25.npy", F_bell_scaled_25)
save("kd_nodscale_a25.npy", F_bell_25)

"""
Kerr-displacement-U
displacement scaling, alpha=3.2
"""

params_ = kdu_params_a32

alpha_i = 3.2

bell_phases = bell_coherent_phases(1, True)

alpha_n = 21

alpha_frac = np.linspace(0.5, 1.5, alpha_n)

L = len(params_[2])

tol = 8

max_cutoff = Fock_cutoff_calc(alpha_i * alpha_frac[-1], tol)

BS_preload = [
    beamsplitter((max_cutoff,) * 4, params_[6][l], params_[7][l]) for l in range(L)
]

kappa = params_[5][0]
K = kerr(max_cutoff, kappa)
K01_preload = np.einsum("ac,bd->abcd", K, K)

F_bell_scaled_32 = []
F_bell_32 = []

for i, a_f in enumerate(alpha_frac):

    alpha = alpha_i * a_f
    cutoff = Fock_cutoff_calc(alpha, tol)

    bell_fock = bell_fock_ket(alpha, bell_phases, 0, cutoff)

    d0 = params_[0] * a_f
    d1 = params_[1] * a_f

    D0i = displacement(cutoff, d0)
    D1i = displacement(cutoff, d1)

    vac = np.array([1 + 0j] + [0] * (cutoff - 1))

    state_f = np.tensordot(D0i @ vac, D1i @ vac, axes=0)
    state_f_ns = np.copy(state_f)

    for l in range(L):

        d0 = params_[2][l] / a_f
        d1 = params_[3][l] / a_f

        theta = params_[6][l]
        phi = params_[7][l]

        D0 = displacement(cutoff, d0)
        D1 = displacement(cutoff, d1)
        D01 = np.einsum("ac,bd->abcd", D0, D1)

        K01 = K01_preload[:cutoff, :cutoff, :cutoff, :cutoff]

        state_f = contract(D01, contract(K01, state_f))

        BS = BS_preload[l][:cutoff, :cutoff, :cutoff, :cutoff]

        state_f = contract(BS, state_f)

        # no scaling of displacements

        d0 = params_[2][l]
        d1 = params_[3][l]

        D0 = displacement(cutoff, d0)
        D1 = displacement(cutoff, d1)
        D01 = np.einsum("ac,bd->abcd", D0, D1)

        state_f_ns = contract(D01, contract(K01, state_f_ns))

        state_f_ns = contract(BS, state_f_ns)

    F_bell_scaled_32 += [twomode_fidelity(state_f, bell_fock)]
    F_bell_32 += [twomode_fidelity(state_f_ns, bell_fock)]

F_bell_scaled_32 = np.array(F_bell_scaled_32)
F_bell_32 = np.array(F_bell_32)

save("kd_dscaling_a32.npy", F_bell_scaled_32)
save("kd_nodscale_a32.npy", F_bell_32)
