"""Generate every figure in figures/ and write results.json (key numbers quoted in the README).
Usage:  python run_all.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import tb_models as tb
import phonon_models as ph

PI = np.pi
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight"})
R = {}  # results


def save(name):
    plt.savefig(f"figures/{name}.png")
    plt.close()


# ---------------------------------------------------------------- 1. 1D chain
def fig_chain():
    k = np.linspace(-PI, PI, 600)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for t, c in [(1.0, "C0"), (0.5, "C1")]:
        ax.plot(k / PI, tb.chain_energy(k, t), c, label=f"t = {t}")
    ax.axhline(0, color="k", lw=0.5)
    ax.annotate("bandwidth 4t", xy=(0.0, -2.0), xytext=(0.15, -1.2), arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel(r"$ka/\pi$")
    ax.set_ylabel(r"$E(k)$ (energy units)")
    ax.set_title(r"1D chain: $E(k) = -2t\cos(ka)$")
    ax.legend()
    save("tb_chain")


# ------------------------------------------------------------------- 2. SSH
def fig_ssh_bands():
    k = np.linspace(-PI, PI, 600)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, t2 in zip(axes, [0.5, 1.0, 1.5]):
        E = tb.ssh_bands(k, 1.0, t2)
        ax.plot(k / PI, E[:, 0], "C0")
        ax.plot(k / PI, E[:, 1], "C3")
        if t2 == 1.0:
            ph_ = "gap closes (critical)"
        else:
            ph_ = f"gap = {2*abs(1-t2):.1f}, |W| = {abs(tb.ssh_winding(1.0, t2))}"
        ax.set_title(f"$t_1$=1, $t_2$={t2}\n{ph_}")
        ax.set_xlabel(r"$k/\pi$")
    axes[0].set_ylabel("E")
    save("ssh_bands")


def fig_ssh_edge():
    N = 30
    t2 = 1.0
    t1s = np.linspace(0, 2, 201)
    spectra = np.array([np.linalg.eigvalsh(tb.ssh_real_space(N, t1, t2)) for t1 in t1s])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(t1s, spectra, "k", lw=0.5)
    mid = spectra[:, N - 1:N + 1]            # the two eigenvalues closest to E = 0
    ax.plot(t1s, mid, "r", lw=1.5)
    ax.axvline(1.0, color="gray", ls="--")
    ax.text(0.45, 2.55, "topological\n(zero modes)", ha="center", bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.text(1.5, 2.55, "trivial", ha="center", bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.set_xlabel(r"$t_1/t_2$")
    ax.set_ylabel("E")
    ax.set_title(f"Open SSH chain, N = {N} cells: spectrum vs. $t_1/t_2$")
    # edge-state wavefunction
    ax = axes[1]
    E, V = np.linalg.eigh(tb.ssh_real_space(N, 0.4, 1.0))
    idx = np.argsort(np.abs(E))[:2]
    sites = np.arange(2 * N)
    p = (V[:, idx] ** 2).sum(axis=1)
    ax.bar(sites, p, color=["C0" if s % 2 == 0 else "C3" for s in sites])
    ax.set_xlabel("site index (blue: sublattice A, red: B)")
    ax.set_ylabel(r"$|\psi|^2$ summed over the 2 zero modes")
    ax.set_title(r"Edge states, $t_1/t_2$ = 0.4 ($|E| <$ " + f"{np.abs(E[idx]).max():.0e})")
    R["ssh_zero_mode_energy_max"] = float(np.abs(E[idx]).max())
    R["ssh_edge_weight_first_last_5_cells"] = float(p[:10].sum() + p[-10:].sum()) / 2.0
    save("ssh_edge_states")


# ----------------------------------------------------------------- 3. graphene
def fig_graphene_bands():
    P = tb.high_symmetry_points(1.0)
    ks, x, ticks = tb.k_path([P["G"], P["M"], P["K"], P["G"]], 300)
    E = tb.graphene_bands(ks[:, 0], ks[:, 1])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, E[:, 0], "C0")
    ax.plot(x, E[:, 1], "C3")
    for tk in ticks:
        ax.axvline(tk, color="k", lw=0.6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([r"$\Gamma$", "M", "K", r"$\Gamma$"])
    ax.set_xlim(0, ticks[-1])
    ax.set_ylabel("E / t")
    ax.set_title("Graphene (nearest-neighbour tight-binding)")
    ax.annotate("Dirac point\n(E = 0)", xy=(ticks[2], 0), xytext=(ticks[1] + 0.12, -2.3),
                arrowprops=dict(arrowstyle="->"))
    save("graphene_bands")
    R["graphene_E_at_Gamma"] = float(tb.graphene_bands(*P["G"])[1])
    R["graphene_E_at_M"] = float(tb.graphene_bands(*P["M"])[1])
    R["graphene_E_at_K"] = float(np.abs(tb.graphene_bands(*P["K"])).max())


def fig_graphene_3d():
    g = np.linspace(-3.0, 3.0, 260)
    KX, KY = np.meshgrid(g, g)
    E = tb.graphene_bands_analytic(KX, KY)
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(KX, KY, E[..., 1], cmap=cm.viridis, linewidth=0, antialiased=True, alpha=0.95)
    ax.plot_surface(KX, KY, E[..., 0], cmap=cm.plasma, linewidth=0, antialiased=True, alpha=0.95)
    ax.set_xlabel(r"$k_x a$")
    ax.set_ylabel(r"$k_y a$")
    ax.set_zlabel("E / t")
    ax.set_title("Graphene bands over the (k_x, k_y) plane: Dirac cones touch at the K points")
    ax.view_init(elev=22, azim=-60)
    save("graphene_3d")


def fig_dirac_cone():
    P = tb.high_symmetry_points(1.0)
    K = P["K"]
    q = np.linspace(-0.5, 0.5, 401)
    QX, QY = np.meshgrid(q, q)
    E = tb.graphene_bands_analytic(K[0] + QX, K[1] + QY)[..., 1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cs = axes[0].contourf(QX, QY, E, 20, cmap="viridis")
    plt.colorbar(cs, ax=axes[0], label="E / t")
    axes[0].set_aspect("equal")
    axes[0].set_xlabel(r"$q_x a$")
    axes[0].set_ylabel(r"$q_y a$")
    axes[0].set_title(r"Upper band near K: circular contours (isotropic cone)")
    qq = np.linspace(-0.4, 0.4, 161)
    Ex = tb.graphene_bands(K[0] + qq, K[1] + 0 * qq)[:, 1]
    mask = np.abs(qq) < 0.15
    vF_fit = np.polyfit(np.abs(qq[mask]), Ex[mask], 1)[0]
    axes[1].plot(qq, Ex, "C3", label="tight-binding")
    axes[1].plot(qq, 1.5 * np.abs(qq), "k--", label=r"$v_F|q|$,  $v_F = 3ta/2 = 1.5\,ta$")
    axes[1].set_xlabel(r"$q_x a$ (cut through K)")
    axes[1].set_ylabel("E / t")
    axes[1].set_title(f"Linear dispersion: fitted slope = {vF_fit:.4f} (exact 1.5)")
    axes[1].legend()
    save("graphene_dirac_cone")
    R["graphene_vF_fit_units_ta"] = float(vF_fit)
    # physical estimate, t = 2.7 eV, a = 1.42 A, hbar = 6.582e-16 eV s
    vF_phys = 1.5 * 2.7 * 1.42e-10 / 6.582e-16
    R["graphene_vF_physical_m_per_s_for_t2.7eV"] = float(vF_phys)


def fig_graphene_dos():
    E, g = tb.graphene_dos(n=1200, bins=500)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(E, g, "C0")
    ax.set_xlabel("E / t")
    ax.set_ylabel("DOS (states per unit cell per t)")
    ax.set_title("Graphene density of states")
    ax.annotate("van Hove\nsingularities\nat |E| = t", xy=(1.0, g.max() * 0.95), xytext=(1.7, g.max() * 0.8),
                arrowprops=dict(arrowstyle="->"))
    ax.annotate("DOS -> 0 at\nthe Dirac point", xy=(0, 0.02), xytext=(-1.0, 0.45 * g.max()),
                arrowprops=dict(arrowstyle="->"))
    save("graphene_dos")
    R["graphene_dos_peak_energy"] = float(abs(E[np.argmax(g)]))


def fig_graphene_mass():
    P = tb.high_symmetry_points(1.0)
    ks, x, ticks = tb.k_path([P["G"], P["M"], P["K"], P["G"]], 300)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for mass, ls in [(0.0, "--"), (0.4, "-")]:
        E = tb.graphene_bands(ks[:, 0], ks[:, 1], mass=mass)
        ax.plot(x, E[:, 0], "C0", ls=ls)
        ax.plot(x, E[:, 1], "C3", ls=ls)
    for tk in ticks:
        ax.axvline(tk, color="k", lw=0.6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([r"$\Gamma$", "M", "K", r"$\Gamma$"])
    ax.set_xlim(0, ticks[-1])
    ax.set_ylabel("E / t")
    ax.set_title(r"Sublattice mass $\Delta$ = 0.4 t opens a gap $2\Delta$ at K (dashed: $\Delta$ = 0)")
    save("graphene_mass_gap")
    Ek = tb.graphene_bands(*P["K"], mass=0.4)
    R["graphene_gap_at_K_for_mass_0.4"] = float(Ek[1] - Ek[0])


# ------------------------------------------------------------------- 4. phonons
def fig_phonon_mono():
    k = np.linspace(-PI, PI, 600)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(k / PI, ph.monoatomic_omega(k), "C0")
    axes[0].set_xlabel(r"$ka/\pi$")
    axes[0].set_ylabel(r"$\omega / \sqrt{K/m}$")
    axes[0].set_title(r"Monoatomic chain: $\omega = 2\sqrt{K/m}\,|\sin(ka/2)|$")
    axes[0].plot(k / PI, np.abs(k), "k--", lw=0.8, label="sound wave  ω = v|k|")
    axes[0].legend()
    N = 400000
    kk = 2 * PI * np.arange(N) / N
    w = ph.monoatomic_omega(kk)
    axes[1].hist(w, bins=80, range=(0, 2), density=True, color="C0", alpha=0.6, label="numerical (N = 4e5 modes)")
    ww = np.linspace(0, 1.995, 500)
    axes[1].plot(ww, (2 / PI) / np.sqrt(4 - ww**2), "k", label=r"$\frac{2}{\pi}\,/\sqrt{\omega_{max}^2-\omega^2}$")
    axes[1].set_ylim(0, 4)
    axes[1].set_xlabel(r"$\omega / \sqrt{K/m}$")
    axes[1].set_ylabel("phonon DOS (per atom)")
    axes[1].set_title("DOS: van Hove singularity at the zone edge")
    axes[1].legend()
    save("phonon_monoatomic")


def fig_phonon_di():
    k = np.linspace(-PI, PI, 600)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, M in zip(axes, [1.0, 2.0, 4.0]):
        w = ph.diatomic_omega(k, 1.0, M, 1.0, 1.0)
        ax.plot(k / PI, w[:, 0], "C0", label="acoustic")
        ax.plot(k / PI, w[:, 1], "C3", label="optical")
        lo, hi = np.sqrt(2 / M), np.sqrt(2.0)
        if M > 1:
            ax.axhspan(lo, hi, color="gray", alpha=0.2)
            ax.text(0, 0.5 * (lo + hi), f"gap\n{lo:.2f} to {hi:.2f}", ha="center", va="center", fontsize=9)
        else:
            ax.text(0, 1.55, "no gap (identical atoms:\nfolded monoatomic band)", ha="center", fontsize=9)
        ax.set_title(f"$m_1$=1, $m_2$={M:g}, $K_1=K_2$=1")
        ax.set_xlabel(r"$ka/\pi$  (a = cell length)")
    axes[0].set_ylabel(r"$\omega / \sqrt{K/m_1}$")
    axes[1].legend(loc="lower right")
    save("phonon_diatomic")
    w = ph.diatomic_omega(PI, 1.0, 4.0, 1.0, 1.0)
    R["diatomic_m2=4_acoustic_max"] = float(w[0])
    R["diatomic_m2=4_optical_min"] = float(w[1])
    R["diatomic_m2=4_optical_top"] = float(ph.diatomic_omega(0.0, 1.0, 4.0, 1.0, 1.0)[1])


def fig_heat_capacity():
    Nk = 20000
    k = 2 * PI * np.arange(Nk) / Nk
    m1, m2, K = 1.0, 2.0, 1.0
    w1 = ph.monoatomic_omega(k)
    w2 = ph.diatomic_omega(k, m1, m2, K, K).ravel()
    Tlog = np.logspace(-2.3, 1.2, 70)
    Tlin = np.linspace(0.005, 0.5, 100)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, T, xs in [(axes[0], Tlog, "log"), (axes[1], Tlin, "linear")]:
        C1 = ph.heat_capacity_per_atom(w1, Nk, T)
        C2 = ph.heat_capacity_per_atom(w2, 2 * Nk, T)
        ax.plot(T, C1, "C0", label="monoatomic chain")
        ax.plot(T, C2, "C3", label=r"diatomic chain ($m_2/m_1$ = 2)")
        ax.set_xscale(xs)
        ax.set_xlabel(r"$k_B T / (\hbar\sqrt{K/m_1})$")
        ax.set_ylabel(r"$C_V$ per atom ($k_B$)")
    axes[0].axhline(1.0, color="k", ls="--", lw=0.8, label="Dulong-Petit: $k_B$ per atom")
    axes[1].plot(Tlin, (PI / 3) * Tlin, "C0:", label=r"1D Debye law, monoatomic: $\frac{\pi}{3}T$")
    axes[1].plot(Tlin, (PI / 6) * np.sqrt(2 * (m1 + m2) / K) * Tlin, "C3:",
                 label=r"1D Debye law, diatomic: $\frac{\pi}{6}\sqrt{2(m_1+m_2)/K}\;T$")
    axes[1].set_xlim(0, 0.5)
    axes[1].set_ylim(0, 0.8)
    axes[0].set_title("Phonon heat capacity (log T axis)")
    axes[1].set_title("Low T: linear in T (1D Debye behaviour)")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[0].legend(loc="center left")
    save("phonon_heat_capacity")
    T0 = 0.02
    c_lo = ph.heat_capacity_per_atom(w1, Nk, [T0])[0]
    R["Cv_monoatomic_lowT_ratio_to_pi_over_3_T"] = float(c_lo / ((PI / 3) * T0))
    c_lo2 = ph.heat_capacity_per_atom(w2, 2 * Nk, [T0])[0]
    R["Cv_diatomic_lowT_ratio_to_debye"] = float(c_lo2 / ((PI / 6) * np.sqrt(2 * (m1 + m2) / K) * T0))
    R["Cv_monoatomic_T200"] = float(ph.heat_capacity_per_atom(w1, Nk, [200.0])[0])
    R["Cv_diatomic_T200"] = float(ph.heat_capacity_per_atom(w2, 2 * Nk, [200.0])[0])


# ---------------------------------------------------- 5. electrons <-> phonons
def fig_bridge():
    k = np.linspace(-PI, PI, 400)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(k / PI, tb.chain_energy(k, 1.0), "C0", lw=3, alpha=0.5, label=r"electrons: $E(k) = -2t\cos k$")
    ax.plot(k / PI, (1.0 / 1.0) * ph.monoatomic_omega(k, 1.0, 1.0) ** 2 - 2.0, "k--",
            label=r"phonons: $(m/K)\,\omega^2 - 2$")
    ax.set_xlabel(r"$k/\pi$")
    ax.set_ylabel("energy (t = 1)")
    ax.set_title("Uniform chain: $\\omega^2 = (K/m)(2 + E/t)$")
    ax.legend()
    ax = axes[1]
    K1, K2, m = 1.0, 0.5, 1.0
    E = tb.ssh_bands(k, K1, K2)
    w2 = ph.diatomic_omega(k, m, m, K1, K2) ** 2
    for j, c in zip(range(2), ["C0", "C3"]):
        ax.plot(k / PI, E[:, j], c, lw=3, alpha=0.5)
    ax.plot(k / PI, (m * w2[:, 0] - (K1 + K2)), "k--")
    ax.plot(k / PI, (m * w2[:, 1] - (K1 + K2)), "k--", label=r"phonons: $m\omega^2-(K_1+K_2)$")
    ax.plot([], [], "C0", lw=3, alpha=0.5, label="electrons: SSH bands $\\pm|t_1+t_2e^{-ik}|$")
    ax.set_xlabel(r"$k/\pi$")
    ax.set_title("Dimerized chain: same band structure (up to sign / shift)")
    ax.legend(fontsize=8)
    save("bridge_electrons_phonons")


# ------------------------------------------------------------- 6. validation fig
def fig_validation():
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    cases = []
    # chain
    N = 30
    cases.append(("1D chain\n(30-site ring)", np.sort(np.linalg.eigvalsh(tb.chain_ring_hamiltonian(N))),
                  np.sort(tb.chain_energy(2 * PI * np.arange(N) / N))))
    # ssh
    N = 20
    k = 2 * PI * np.arange(N) / N
    cases.append(("SSH ring\n(20 cells)", np.sort(np.linalg.eigvalsh(tb.ssh_real_space(N, 1.0, 0.5, True))),
                  np.sort(tb.ssh_bands(k, 1.0, 0.5).ravel())))
    # graphene
    cases.append(("graphene torus\n(8 x 8 cells, 128 sites)",
                  np.sort(np.linalg.eigvalsh(tb.graphene_torus(8, 8))), tb.torus_bloch_eigenvalues(8, 8)))
    # phonon diatomic
    N = 20
    k = 2 * PI * np.arange(N) / N
    cases.append(("diatomic phonon ring\n(20 cells)", np.sort(ph.omegas_from_matrix(ph.diatomic_ring(N, 1.0, 2.5, 1.0, 0.6))),
                  np.sort(ph.diatomic_omega(k, 1.0, 2.5, 1.0, 0.6).ravel())))
    errs = {}
    for j, (title, num, ana) in enumerate(cases):
        axes[0, j].plot(ana, num, "o", ms=3)
        lim = [min(ana.min(), num.min()), max(ana.max(), num.max())]
        axes[0, j].plot(lim, lim, "k--", lw=0.8)
        axes[0, j].set_title(title, fontsize=10)
        axes[0, j].set_xlabel("Bloch / analytic")
        axes[0, j].set_ylabel("real-space diagonalization")
        axes[1, j].plot(num - ana, "o", ms=3, color="C3")
        axes[1, j].set_xlabel("level index")
        axes[1, j].set_ylabel("difference")
        err = float(np.max(np.abs(num - ana)))
        errs[title.split("\n")[0]] = err
        axes[1, j].set_title(f"max |difference| = {err:.1e}", fontsize=10)
    fig.suptitle("Two independent methods agree: real-space finite system vs. Bloch (k-space) solution", y=1.02)
    plt.tight_layout()
    save("validation_ring_vs_bloch")
    R["validation_max_abs_errors"] = errs


if __name__ == "__main__":
    for fn in [fig_chain, fig_ssh_bands, fig_ssh_edge, fig_graphene_bands, fig_graphene_3d,
               fig_dirac_cone, fig_graphene_dos, fig_graphene_mass, fig_phonon_mono, fig_phonon_di,
               fig_heat_capacity, fig_bridge, fig_validation]:
        fn()
        print("done", fn.__name__, flush=True)
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2)
    print(json.dumps(R, indent=2))
