import numpy as np

import matplotlib.pyplot as plt
import matplotlib

plt.rcParams.update(
    {"text.usetex": True, "font.family": "Computer Modern Roman", "font.size": 8}
)

column_width = 246 / 72


def load(fname):
    return np.load("./data/" + fname)


save_figures = True

"""
Kerr-displacement
optimised Kd(U) params
"""

# all
kd_params = np.load("./data/" + "kd_params.npy", allow_pickle=True)
# max values
params = [kd_params[0][-1], kd_params[1][-1], kd_params[2][-1]]
# from scaled parameters
kd_params_s = np.load("./data/" + "kd_params_s.npy", allow_pickle=True)
# bell
kdu_params = np.load("./data/" + "kdu_params.npy", allow_pickle=True)
# bell alpha=3.2 case
kdu_params_a32 = np.load(
    "./data/" + "kdu_params_q4_a32_L20_F0986.npy", allow_pickle=True
)

"""
Kerr-DFT
probability and fidelity of L-cat generation
"""

alpha_max_out = 8.5

q_max = 8
q_ = [q for q in range(4, q_max + 2, 2)]
alpha_points = int(alpha_max_out * 10)

alphas = np.zeros((q_max - 1, alpha_points))

for i, q in enumerate(q_):

    # input amplitude amplitudes calculated via scaling factor
    alpha_max_in = alpha_max_out / q**0.5
    alphas_ = np.linspace(0.1, alpha_max_in, alpha_points)

    alphas[i] = alphas_

kdft_probabilities = load("kdft_probabilities.npy")
kdft_fidelities = load("kdft_fidelities.npy")

fig, axs = plt.subplots(2, 2, figsize=(2 * column_width, 3), dpi=300)

colours = [f"tab:{c}" for c in ("blue", "orange", "green")]

for i, q in enumerate(q_):
    for Z in (0, 1):

        ax = axs[0, Z]
        # fidelities
        ax.semilogy(
            alphas[i] * q**0.5,
            1 - kdft_fidelities[Z, i],
            linestyle="solid",
            color=colours[i],
        )
        ax.set_xticklabels([])
        ax.set_yticks([1e-1, 1e-4, 1e-7, 1e-10])

        ax = axs[1, Z]
        # probabilities
        ax.axhline(y=q ** (1 - q), color="lightgrey", linestyle="dashed", linewidth=1)
        ax.semilogy(
            alphas[i] * q**0.5,
            kdft_probabilities[Z, i],
            linestyle="dashed",
            label=f"$L={(1,2,3)[i]}$",
            color=colours[i],
        )
        ax.set_yticks([1e-1, 1e-4, 1e-7, 1e-10])

for i in (0, 1):

    axs[0, i].grid(visible=True, linestyle="dotted")
    axs[1, i].grid(visible=True, linestyle="dotted", axis="x")
    axs[i, 1].set_yticklabels([])

    for j in (0, 1):
        ax = axs[i, j]

        ax.set_xlim(0, 8.6)
        ax.set_ylim(1e-10, 10)

        ax.set_xticks([i for i in range(9)])

axs[0, 0].set_ylabel("Infidelity, $1-F$")
axs[1, 0].set_ylabel("Probability")

axs[0, 0].set_title(r"$\vert \tilde{0}_L \rangle$")
axs[0, 1].set_title(r"$\vert \tilde{1}_L \rangle$")

axs[1, 0].legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)

plt.tight_layout()
plt.subplots_adjust(hspace=0.2, wspace=0.05, bottom=0.17)

fig.text(0.46, 0.05, r"Output amplitude, $\alpha$")

if save_figures:
    plt.savefig("qcat_fp.pdf")
plt.show()

"""
probabilistic Bell cats
probability of Bell cat generation
"""

L_ = (1, 3)
alpha_out = np.linspace(0.1, 8.5, 85)

pbell_probabilities = load("pbell_probabilities.npy")

fig, ax = plt.subplots(1, figsize=(column_width, 1.5), dpi=300)

colours = ("tab:blue", "tab:green")

for i, L in enumerate(L_):
    ax.semilogy(
        alpha_out,
        pbell_probabilities[i],
        linestyle="dashed",
        label=f"$L={L}$",
        color=colours[i],
    )

ax.set_xlim(0, 8.6)
ax.set_ylim(1e-16, 10)
ax.set_xticks([i for i in range(9)])

ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)

ax.grid(visible=True, linestyle="dotted")

ax.set_xlabel(r"Output amplitude, $\alpha$")
ax.set_ylabel("Probability")

plt.tight_layout()

if save_figures:
    plt.savefig("bellcat_p.pdf")
plt.show()

"""
Kerr-displacement
wigner functions and fringes for q=2, cats vs. Kerr state
"""

extent = 10

kd_wigners3 = load("kd_wigners3.npy")

norm = np.max(kd_wigners3)

fig, axs = plt.subplots(2, 3, figsize=(column_width, 2.3), dpi=300)

pixels = 60
a = pixels
b = 200 - a

labels = (
    r"$\vert \tilde{0}_0 \rangle$",
    r"$\hat{K}(1/2)\vert \alpha \rangle$",
    r"$\vert \tilde{1}_0 \rangle$",
)

ext = [-extent, extent, -extent, extent]

for i in range(3):
    axs[0, i].imshow(kd_wigners3[i], cmap="bwr", vmin=-norm, vmax=norm, extent=ext)
    # fringes
    axs[1, i].imshow(
        kd_wigners3[i][a:b, a:b], cmap="bwr", vmin=-norm, vmax=norm, extent=ext
    )
    axs[1, i].axhline(y=0, color="lightgrey", linestyle="dashed", linewidth=1)
    for j in range(2):
        axs[j, i].set_xticks([])
        axs[j, i].set_yticks([])
        axs[j, i].text(x=-9, y=-9, s=labels[i], size="medium")

plt.tight_layout()
if save_figures:
    plt.savefig("wigs.pdf")
plt.show()

"""
Kerr-displacement
wigner function stages q=4
"""

d_ = list(params[0][0]) + list(params[0][1])
extent = 10

kd_wigners_stages = load("kd_wigners_stages.npy")
kd_wigners_stages_f = load("kd_wigners_stages_f.npy")

norm = np.max(kd_wigners_stages)

fig, axs = plt.subplots(2, 7, figsize=(2 * column_width, 2.3), dpi=300)

pixels = 60
a = pixels
b = 200 - a

for i in range(7):
    axs[0, i].imshow(
        kd_wigners_stages[i], cmap="bwr", vmin=-norm, vmax=norm, extent=ext
    )
    # fringes
    axs[1, i].imshow(
        kd_wigners_stages[i][a:b, a:b], cmap="bwr", vmin=-norm, vmax=norm, extent=ext
    )

    if i < 6:
        axs[0, i].set_title(rf"$F \approx {kd_wigners_stages_f[i]:.2f}$", size="medium")
        axs[1, i].set_xlabel(rf"$m={i}$")
    else:
        axs[0, i].set_title("target")

    for j in range(2):
        axs[j, i].axhline(
            y=0, color="lightgrey", linestyle="dashed", linewidth=(0.5, 1)[j]
        )
        axs[j, i].axvline(
            x=0, color="lightgrey", linestyle="dashed", linewidth=(0.5, 1)[j]
        )
        axs[j, i].set_xticks([])
        axs[j, i].set_yticks([])

plt.tight_layout()
if save_figures:
    plt.savefig("wig_stages4.pdf")
plt.show()

print("wig_stages4.pdf beta_j:", np.array(d_).round(3))

"""
Kerr-displacement
fidelities after single-stage DK
"""

q_ = (2, 4, 6, 8)
D_ = np.linspace(0.0, 0.5, 51)

kd_m1_fidelities = load("kd_m1_fidelities.npy")

c_ = ["tab:gray", "tab:blue", "tab:orange", "tab:green"]

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

L_ = (0, 1, 2, 3)

for i in range(len(q_)):
    ax.plot(
        D_, kd_m1_fidelities[i, 0], label=f"$L={L_[i]}$", linestyle="solid", color=c_[i]
    )

for i in range(len(q_)):
    ax.plot(D_, kd_m1_fidelities[i, 1], linestyle="dashed", color=c_[i])

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_ylim(-0.05, 1.05)
ax.set_xlabel(r"Magnitude of displacement, $|\beta|$")
ax.set_ylabel("Fidelity, $F$")
ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)
plt.tight_layout()
if save_figures:
    plt.savefig("single_stage.pdf")
plt.show()

print("fidelity to |1>:", np.max(kd_m1_fidelities[:, 1, :], axis=1))
print("fidelity to |0>:", np.max(kd_m1_fidelities[:, 0, :], axis=1))

"""
Kerr-displacement
2-cat single-stage fidelities
"""

alpha_ = (2, 4, 6, 8)
D_ = np.linspace(0.0, 0.5, 51)

kd_m1_q2_fidelities = load("kd_m1_q2_fidelities.npy")

cmap = matplotlib.colormaps["Blues"]
c_ = cmap(np.linspace(0.4, 1, len(alpha_)))

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

L_ = (0,)

for j in range(len(alpha_)):
    ax.plot(
        D_,
        kd_m1_q2_fidelities[j],
        linestyle="solid",
        color=c_[j],
        label=rf"$\alpha={alpha_[j]}$",
    )

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_ylim(-0.05, 1.05)
ax.set_xlabel(r"Magnitude of displacement, $|\beta|$")
ax.set_ylabel("Fidelity, $F$")
ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)

plt.tight_layout()
if save_figures:
    plt.savefig("single_stage_twocat.pdf")
plt.show()

"""
Kerr-displacement
scaling parameters, Fock implementation
"""

alpha_n = 51
alpha_frac = np.linspace(0.5, 1.5, alpha_n)

kd_dscaling_fidelities = load("kd_dscaling_fidelities.npy")
kd_nodscale_fidelities = load("kd_nodscale_fidelities.npy")

c_ = matplotlib.colormaps["tab10"].colors

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

L_ = (1, 2, 3)

for i in range(3):
    ax.plot(
        alpha_frac,
        kd_dscaling_fidelities[i],
        linestyle="solid",
        color=c_[i],
        label=f"$L={L_[i]}$",
    )
    ax.plot(alpha_frac, kd_nodscale_fidelities[i], linestyle="dashed", color=c_[i])


ax.set_ylim(-0.05, 1.05)
ax.set_xticks([0.5, 0.75, 1, 1.25, 1.5])

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)
ax.set_ylabel("Fidelity, $F$")
ax.set_xlabel(r"Fraction of original amplitude, $\alpha'_t / \alpha_t$")
plt.tight_layout()
if save_figures:
    plt.savefig("param_scaling.pdf")
plt.show()

"""
Kerr-displacement
fidelity of scaled params further optimised
"""

alpha_n = 6
alpha_frac = np.linspace(1, 1.5, alpha_n)

kd_dscaling_opt = load("kd_dscaling_opt.npy")
kd_dscaling_non = load("kd_dscaling_non.npy")

c_ = matplotlib.colormaps["tab10"].colors

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

L_ = (1, 2, 3)

for i in range(3):
    ax.plot(alpha_frac, kd_dscaling_non[i], linestyle="solid", label=f"$L={L_[i]}$")
    ax.scatter(alpha_frac, kd_dscaling_opt[i], marker="x", color=c_[i], zorder=100)

ax.set_ylim(0.97, 1.002)

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_ylabel("Fidelity, $F$")
ax.set_xlabel(r"Fraction of original amplitude, $\alpha'_t / \alpha_t$")

ax.legend(frameon=False, labelspacing=0.1, borderpad=0.2, handlelength=1, ncols=3)
ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)

plt.tight_layout()
if save_figures:
    plt.savefig("scale_opt.pdf")
plt.show()

"""
Kerr-displacement
all opt results
"""

kd_fidelities = load("kd_fidelities.npy")

c_ = matplotlib.colormaps["tab10"].colors

L_ = (1, 2, 3)

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

m_ = [5, 9, 13]

stages_ = [i for i in range(1, 16)]

for i in range(3):
    ax.plot(stages_, kd_fidelities[i], label=f"$L={L_[i]}$")
    ax.axvline(x=m_[i], linestyle='dashed', alpha=0.5, color=c_[i])

ax.set_xticks([i for i in range(1, 16, 2)])

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_xlabel(r"Number of stages, $m$")
ax.set_ylabel("Fidelity, $F$")

ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)
plt.tight_layout()
if save_figures:
    plt.savefig("opt_fidelities.pdf")
plt.show()

"""
Kerr-displacement
fidelities at each stage
"""

kd_fidelities_stages = load("kd_fidelities_stages.npy")

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

# max stages at each L
s_ = (5, 9, 13)
stages = [i for i in range(1, 14)]

L_ = (1, 2, 3)

for i in range(3):
    s = s_[i]
    ax.plot(
        stages[:s],
        kd_fidelities_stages[i, :s, 1],
        linestyle="solid",
        label=f"$L={L_[i]}$",
    )

ax.set_xticks([i for i in range(1, 14, 2)])

ax.set_ylim(-0.05, 1.05)

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_ylabel("Fidelity, $F$")
ax.set_xlabel(r"Stage number, $m$")

ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)

plt.tight_layout()
if save_figures:
    plt.savefig("fidelity_stages.pdf")
plt.show()

"""
Kerr-displacement-U
all results
"""

kdu_fidelities = load("kdu_fidelities.npy")

L_ = (1, 2, 3)

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

stages_ = [i for i in range(1, 32)]

m_ = (20, 31, 31)

for i in range(3):
    ax.plot(stages_, kdu_fidelities[i], label=f"$L={L_[i]}$")

ax.set_xticks([i for i in range(1, 32, 2)])
ax.set_yticks([i / 5 for i in range(6)])

ax.set_ylim(-0.05, 1.05)

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_xlabel("Number of stages, $m$")

ax.set_ylabel("Fidelity, $F$")

ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)
plt.tight_layout()
if save_figures:
    plt.savefig("bell_opt_fidelities.pdf")
plt.show()

"""
Kerr-displacement-U
curve fitting
"""

def func(x, a, b, c, d, e):
    return 1 - 1 / (1 + a * x + b * x**2 + c * x**3 + d * x**4 + e * x**5)

kdu_curve_fit_params = np.load("./data/kdu_curve_fit_params.npy", allow_pickle=True)

c_ = matplotlib.colormaps["tab10"].colors

L_ = (1, 2, 3)

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

m_max = 60
m_max = 100
stages_ = [i for i in range(1, m_max + 1)]

m_ = kdu_fidelities.shape[1]

F_fit = np.zeros((3, m_max))
F_par = []

for i in range(3):

    F_ = kdu_fidelities[i]

    ax.plot(
        stages_[: m_], kdu_fidelities[i], label=f"$L={L_[i]}$", color=c_[i]
    )

    F_p = kdu_curve_fit_params[i]

    F_fit[i] = func(np.array(stages_, dtype=float), *F_p)
    ax.plot(stages_, F_fit[i], linestyle="dashed", color=c_[i], alpha=0.5)

ax.set_xticks([i for i in range(0, m_max + 1, 10)])
ax.set_yticks([i / 5 for i in range(6)])

ax.set_xlim(-1, m_max + 1)
ax.set_ylim(-0.05, 1.05)

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_xlabel("Number of stages, $m$")

ax.set_ylabel("Fidelity, $F$")

ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)
plt.tight_layout()
if save_figures:
     plt.savefig("kdu_curve_fit.pdf")
plt.show()

"""
Kerr-displacement-U
displacement scaling, alpha=2.5
displacement scaling, alpha=3.2
"""

alpha_n = 21
alpha_frac = np.linspace(0.5, 1.5, alpha_n)

kd_dscaling_a25 = load("kd_dscaling_a25.npy")
kd_nodscale_a25 = load("kd_nodscale_a25.npy")

kd_dscaling_a32 = load("kd_dscaling_a32.npy")
kd_nodscale_a32 = load("kd_nodscale_a32.npy")

c_ = matplotlib.colormaps["tab20c"].colors

fig, ax = plt.subplots(1, 1, figsize=(column_width, 2), dpi=300)

L_ = (1, 2, 3)


ax.plot(
    alpha_frac,
    kd_dscaling_a25 / kd_dscaling_a25[11],
    linestyle="solid",
    color=c_[2],
    label=r"$\alpha_t=2.5$, $F\approx 98.4\%$",
    zorder=100,
)
ax.plot(
    alpha_frac,
    kd_nodscale_a25 / kd_dscaling_a25[11],
    linestyle="dashed",
    color=c_[2],
    zorder=100,
)

ax.set_ylabel("Fidelity ratio, $F'/F$")


ax.plot(
    alpha_frac,
    kd_dscaling_a32 / kd_dscaling_a32[11],
    linestyle="solid",
    color=c_[0],
    label=r"$\alpha_t=3.2$, $F\approx 97.6\%$",
    zorder=100,
)
ax.plot(
    alpha_frac,
    kd_nodscale_a32 / kd_dscaling_a32[11],
    linestyle="dashed",
    color=c_[0],
    zorder=100,
)


ax.axhline(y=1, linestyle="dashed", color="lightgrey", linewidth=0.8)

ax.set_ylim(0.2, 1.05)
ax.set_xticks([0.5, 0.75, 1, 1.25, 1.5])

ax.grid(visible=True, linestyle="dotted")
ax.grid(visible=True, linestyle="dotted", axis="x")

ax.set_xlabel(r"Fraction of original amplitude, $\alpha'_t / \alpha_t$")


ax.legend(frameon=True, labelspacing=0.1, borderpad=0.4, handlelength=1, ncols=1)

plt.tight_layout()
if save_figures:
    plt.savefig("bell_param_scaling.pdf")
plt.show()
