"""Validation suite. Run:  python tests.py
Every physical claim made in the README is backed by a check here."""
import numpy as np
import tb_models as tb
import phonon_models as ph

PI = np.pi
n_pass = 0


def ok(msg):
    global n_pass
    n_pass += 1
    print("PASS", msg)


# ============================ TIGHT-BINDING ================================
def test_chain_ring_vs_analytic():
    for N, t, eps0 in [(12, 1.0, 0.0), (31, 0.7, 0.3)]:
        num = np.sort(np.linalg.eigvalsh(tb.chain_ring_hamiltonian(N, t, eps0)))
        k = 2 * PI * np.arange(N) / N
        ana = np.sort(tb.chain_energy(k, t, eps0))
        assert np.max(np.abs(num - ana)) < 1e-12
    ok("1D chain: ring diagonalization == eps0 - 2t cos(k)")


def test_chain_band_edges():
    k = np.linspace(-PI, PI, 100001)
    E = tb.chain_energy(k, t=1.0)
    assert abs(E.min() + 2) < 1e-9 and abs(E.max() - 2) < 1e-9
    assert abs(tb.chain_energy(0.0) + 2) < 1e-12
    # effective mass at band bottom: E ~ -2t + t k^2  => m* = 1/(2 t a^2)
    kk = 1e-3
    curv = (tb.chain_energy(kk) - tb.chain_energy(0.0)) / kk**2
    assert abs(curv - 1.0) < 1e-5
    ok("1D chain: bandwidth 4t, band bottom -2t at k=0, curvature t (m* = 1/(2 t a^2))")


def test_ssh_ring_vs_bloch():
    for N, t1, t2 in [(10, 1.0, 0.5), (13, 0.4, 1.3), (8, 1.0, 1.0)]:
        num = np.sort(np.linalg.eigvalsh(tb.ssh_real_space(N, t1, t2, periodic=True)))
        k = 2 * PI * np.arange(N) / N
        E = tb.ssh_bands(k, t1, t2).ravel()
        ana = np.sort(np.concatenate([-np.abs(t1 + t2 * np.exp(-1j * k)),
                                      np.abs(t1 + t2 * np.exp(-1j * k))]))
        assert np.max(np.abs(num - np.sort(E))) < 1e-12
        assert np.max(np.abs(num - ana)) < 1e-12
    ok("SSH: ring diagonalization == Bloch bands == +-|t1 + t2 e^{-ik}|")


def test_ssh_gap_and_closing():
    k = np.linspace(-PI, PI, 200001)
    for t1, t2 in [(1.0, 0.5), (0.5, 1.0), (1.0, 1.3)]:
        E = tb.ssh_bands(k, t1, t2)
        gap = (E[:, 1] - E[:, 0]).min()
        assert abs(gap - 2 * abs(t1 - t2)) < 1e-6
    gap0 = (tb.ssh_bands(k, 1.0, 1.0)[:, 1] - tb.ssh_bands(k, 1.0, 1.0)[:, 0]).min()
    assert gap0 < 1e-6
    ok("SSH: gap = 2|t1 - t2| (at k = pi), closes at t1 = t2")


def test_ssh_winding():
    assert abs(tb.ssh_winding(0.5, 1.0)) == 1
    assert abs(tb.ssh_winding(0.2, 1.7)) == 1
    assert tb.ssh_winding(1.0, 0.5) == 0
    assert tb.ssh_winding(1.5, 0.3) == 0
    ok("SSH: winding number |W| = 1 for t1 < t2, 0 for t1 > t2")


def test_ssh_edge_states():
    N = 40
    # topological: t1 < t2 -> two zero modes
    E, V = np.linalg.eigh(tb.ssh_real_space(N, 0.5, 1.0))
    idx = np.argsort(np.abs(E))[:2]
    assert np.all(np.abs(E[idx]) < 1e-6)
    assert np.sum(np.abs(E) < 1e-6) == 2
    for i in idx:
        p = V[:, i] ** 2
        edge = p[:10].sum() + p[-10:].sum()   # first/last 5 cells
        assert edge > 0.99
    # edge states live on opposite ends: sublattice structure A (left), B (right)
    # trivial: t1 > t2 -> no in-gap states, smallest |E| close to |t1 - t2|
    E2 = np.linalg.eigvalsh(tb.ssh_real_space(N, 1.0, 0.5))
    assert np.min(np.abs(E2)) > 0.45
    ok("SSH: open chain has exactly 2 localized zero modes iff t1 < t2")


# graphene
def test_graphene_geometry():
    a1, a2 = tb.lattice_vectors(1.0)
    b1, b2 = tb.reciprocal_vectors(1.0)
    G = np.array([[a1 @ b1, a1 @ b2], [a2 @ b1, a2 @ b2]])
    assert np.allclose(G, 2 * PI * np.eye(2))
    d = tb.nn_vectors(1.0)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.allclose(d[0] - d[1], a1) and np.allclose(d[0] - d[2], a2)
    ok("graphene: a_i.b_j = 2 pi delta_ij, |delta| = a, bond vectors consistent with lattice")


def test_graphene_points():
    P = tb.high_symmetry_points(1.0)
    E_K = tb.graphene_bands(*P["K"])
    assert np.max(np.abs(E_K)) < 1e-12
    E_Kp = tb.graphene_bands(*(-P["K"]))
    assert np.max(np.abs(E_Kp)) < 1e-12
    assert np.allclose(tb.graphene_bands(*P["G"]), [-3, 3], atol=1e-12)
    assert np.allclose(tb.graphene_bands(*P["M"]), [-1, 1], atol=1e-12)
    # |K| is a corner of the hexagonal zone, |M| the edge midpoint: |M| = |K| cos(30 deg)
    assert abs(np.linalg.norm(P["M"]) - np.linalg.norm(P["K"]) * np.cos(PI / 6)) < 1e-12
    ok("graphene: E=0 at K and K', E=+-3t at Gamma, E=+-t at M")


def test_graphene_analytic_and_symmetry():
    rng = np.random.default_rng(0)
    kx, ky = rng.uniform(-4, 4, 500), rng.uniform(-4, 4, 500)
    for mass in (0.0, 0.4):
        num = tb.graphene_bands(kx, ky, 1.3, mass)
        ana = tb.graphene_bands_analytic(kx, ky, 1.3, mass)
        assert np.max(np.abs(num - ana)) < 1e-12
    E = tb.graphene_bands(kx, ky)
    assert np.allclose(E[:, 0], -E[:, 1], atol=1e-12)          # particle-hole symmetry
    b1, b2 = tb.reciprocal_vectors(1.0)
    shifted = tb.graphene_bands(kx + b1[0] + 2 * b2[0], ky + b1[1] + 2 * b2[1])
    assert np.allclose(E, shifted, atol=1e-10)                  # periodic in reciprocal lattice
    assert np.allclose(tb.graphene_bands(-kx, -ky), E, atol=1e-12)   # E(k) = E(-k)
    ok("graphene: matrix diag == closed form; particle-hole symmetric; periodic in G; E(k)=E(-k)")


def test_graphene_torus_vs_bloch():
    for (N1, N2, t, mass) in [(6, 6, 1.0, 0.0), (5, 7, 2.1, 0.0), (6, 4, 1.0, 0.35)]:
        num = np.sort(np.linalg.eigvalsh(tb.graphene_torus(N1, N2, t, mass)))
        ana = tb.torus_bloch_eigenvalues(N1, N2, t, mass)
        assert np.max(np.abs(num - ana)) < 1e-11
    ok("graphene: real-space torus (up to 72 sites) == Bloch bands at allowed k (incl. mass term)")


def test_dirac_velocity():
    # vF = 3 t a / 2  (hbar = 1)
    for t, a in [(1.0, 1.0), (2.7, 1.42)]:
        K = tb.high_symmetry_points(a)["K"]
        q = 1e-5
        for direction in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.6, 0.8])):
            E = tb.graphene_bands(*(K + q * direction), t=t, a=a)[1]
            assert abs(E / q - 1.5 * t * a) / (1.5 * t * a) < 1e-4   # isotropic cone
    ok("graphene: Dirac cone is isotropic with v_F = 3 t a / 2")


def test_graphene_mass_gap():
    P = tb.high_symmetry_points(1.0)
    for mass in (0.1, 0.5):
        E = tb.graphene_bands(*P["K"], mass=mass)
        assert abs((E[1] - E[0]) - 2 * mass) < 1e-12
    ks, _, _ = tb.k_path([P["G"], P["M"], P["K"], P["G"]], 400)
    Eall = tb.graphene_bands(ks[:, 0], ks[:, 1], mass=0.5)
    assert abs((Eall[:, 1] - Eall[:, 0]).min() - 1.0) < 1e-9       # global gap is at K
    ok("graphene: sublattice mass term opens gap 2*mass at K (the global minimum)")


def test_graphene_dos():
    E, g = tb.graphene_dos(n=600, bins=300)
    assert abs(np.sum(g) * (E[1] - E[0]) - 2.0) < 1e-9             # 2 states per cell
    assert np.all(g[np.abs(E) > 3.03] == 0)                         # no states outside |E| > 3t
    iv = np.argmax(g)
    assert abs(abs(E[iv]) - 1.0) < 0.05                             # van Hove peak at |E| = t
    near0 = g[np.abs(E) < 0.08]
    assert near0.max() < 0.25 * g.max()                              # DOS vanishes at Dirac point
    ok("graphene DOS: normalized to 2 states/cell, van Hove peaks at |E|=t, ~0 at Dirac point")


# ============================== PHONONS ====================================
def test_monoatomic_ring():
    for N, K, m in [(12, 1.0, 1.0), (25, 3.0, 0.7)]:
        w = np.sort(ph.omegas_from_matrix(ph.ring_dynamical_matrix([m] * N, [K] * N)))
        k = 2 * PI * np.arange(N) / N
        ana = np.sort(ph.monoatomic_omega(k, K, m))
        assert np.max(np.abs(w - ana)) < 1e-7
    ok("phonons (monoatomic): ring == 2 sqrt(K/m)|sin(k/2)|")


def test_monoatomic_sound_velocity():
    k = 1e-4
    assert abs(ph.monoatomic_omega(k, 2.0, 0.5) / k - np.sqrt(2.0 / 0.5)) < 1e-6
    assert abs(ph.monoatomic_omega(PI, 2.0, 0.5) - 2 * np.sqrt(2.0 / 0.5)) < 1e-12
    ok("phonons (monoatomic): sound velocity sqrt(K/m), max frequency 2 sqrt(K/m) at zone edge")


def test_diatomic_ring_vs_bloch_vs_analytic():
    for (N, m1, m2, K1, K2) in [(10, 1.0, 2.0, 1.0, 1.0), (9, 1.0, 3.5, 1.0, 0.4), (8, 2.0, 2.0, 1.0, 0.5)]:
        w_ring = np.sort(ph.omegas_from_matrix(ph.diatomic_ring(N, m1, m2, K1, K2)))
        k = 2 * PI * np.arange(N) / N
        w_bloch = np.sort(ph.diatomic_omega(k, m1, m2, K1, K2).ravel())
        assert np.max(np.abs(w_ring - w_bloch)) < 1e-7
    # closed form (equal springs)
    k = np.linspace(-PI, PI, 777)
    for m1, m2 in [(1.0, 2.0), (1.0, 5.0), (3.0, 3.0)]:
        a = ph.diatomic_omega(k, m1, m2, 1.7, 1.7)
        b = ph.diatomic_omega_analytic(k, m1, m2, 1.7)
        assert np.max(np.abs(a - b)) < 1e-7
    ok("phonons (diatomic): ring == Bloch D(k) == closed-form dispersion")


def test_diatomic_special_points():
    K, m1, m2 = 1.0, 1.0, 3.0    # m2 heavier
    w0 = ph.diatomic_omega(0.0, m1, m2, K, K)
    assert abs(w0[0]) < 1e-7                                          # acoustic zero at k=0
    assert abs(w0[1] - np.sqrt(2 * K * (1 / m1 + 1 / m2))) < 1e-12    # optical top at k=0
    wpi = ph.diatomic_omega(PI, m1, m2, K, K)
    assert abs(wpi[0] - np.sqrt(2 * K / m2)) < 1e-12                  # acoustic max (heavy mass)
    assert abs(wpi[1] - np.sqrt(2 * K / m1)) < 1e-12                  # optical min (light mass)
    assert wpi[1] > wpi[0]                                            # gap exists for m1 != m2
    wpi_eq = ph.diatomic_omega(PI, 2.0, 2.0, K, K)
    assert abs(wpi_eq[1] - wpi_eq[0]) < 1e-7                          # gap closes for m1 = m2
    # sound velocity of acoustic branch: a sqrt(K / (2 (m1 + m2)))
    kk = 1e-4
    v = ph.diatomic_omega(kk, m1, m2, K, K)[0] / kk
    assert abs(v - np.sqrt(K / (2 * (m1 + m2)))) < 1e-6
    ok("phonons (diatomic): omega_ac(0)=0, optical top, gap edges sqrt(2K/m), gap closes if m1=m2, sound speed")


def test_electron_phonon_mapping():
    # Uniform chain: D = (K/m)(2 + H/t),  H = tight-binding ring with hopping t
    N, K, m, t = 14, 2.3, 0.8, 1.0
    D = ph.ring_dynamical_matrix([m] * N, [K] * N)
    H = tb.chain_ring_hamiltonian(N, t)
    assert np.max(np.abs(D - (K / m) * (2 * np.eye(N) + H / t))) < 1e-12
    # Dimerized chain with equal masses: w^2 = ((K1+K2) -+ |h|)/m == SSH bands with t1=K1, t2=K2
    k = np.linspace(-PI, PI, 501)
    K1, K2, m = 1.0, 0.45, 1.6
    w2 = ph.diatomic_omega(k, m, m, K1, K2) ** 2
    E = tb.ssh_bands(k, K1, K2)
    pred = np.sort((K1 + K2 - E) / m, axis=-1)
    assert np.max(np.abs(np.sort(w2, axis=-1) - pred)) < 1e-12
    ok("mapping: phonon dynamical matrix = (K/m)(2 + H_TB/t); dimerized chain w^2 = ((K1+K2) -+ E_SSH)/m")


def test_heat_capacity_limits():
    Nk = 20000
    k = 2 * PI * np.arange(Nk) / Nk
    w_mono = ph.monoatomic_omega(k, 1.0, 1.0)
    # high T: Dulong-Petit, C -> k_B per atom
    C_hi = ph.heat_capacity_per_atom(w_mono, Nk, [200.0])[0]
    assert abs(C_hi - 1.0) < 1e-3
    # low T: C/N = (pi/3) T / omega0  (1D Debye law, linear in T)
    T = 0.02
    C_lo = ph.heat_capacity_per_atom(w_mono, Nk, [T])[0]
    assert abs(C_lo / ((PI / 3) * T) - 1) < 0.01
    # diatomic: Dulong-Petit and linear low-T law
    m1, m2, K = 1.0, 2.0, 1.0
    w_d = ph.diatomic_omega(k, m1, m2, K, K).ravel()
    C_hi = ph.heat_capacity_per_atom(w_d, 2 * Nk, [200.0])[0]
    assert abs(C_hi - 1.0) < 1e-3
    C_lo = ph.heat_capacity_per_atom(w_d, 2 * Nk, [T])[0]
    pred = (PI / 6) * T * np.sqrt(2 * (m1 + m2) / K)
    assert abs(C_lo / pred - 1) < 0.01
    ok("thermodynamics: C_V -> k_B per atom at high T; C_V = (pi/3) T/omega0 (1D Debye) at low T")


def test_phonon_dos_vs_analytic():
    N = 400000
    k = 2 * PI * np.arange(N) / N
    w = ph.monoatomic_omega(k)
    hist, edges = np.histogram(w, bins=60, range=(0, 2.0), density=True)
    mid = 0.5 * (edges[1:] + edges[:-1])
    # analytic g(w) = (2/pi)/sqrt(wmax^2 - w^2), integrated over each bin for exactness
    F = lambda x: (2 / PI) * np.arcsin(np.clip(x / 2.0, -1, 1))
    exact = (F(edges[1:]) - F(edges[:-1])) / (edges[1:] - edges[:-1])
    assert np.max(np.abs(hist - exact) / exact) < 0.02
    ok("phonon DOS (monoatomic): histogram == (2/pi)/sqrt(wmax^2 - w^2) with van Hove singularity at zone edge")


if __name__ == "__main__":
    # logical order: electrons first, then phonons, then mapping and thermodynamics
    order = ["test_chain_ring_vs_analytic", "test_chain_band_edges", "test_ssh_ring_vs_bloch",
             "test_ssh_gap_and_closing", "test_ssh_winding", "test_ssh_edge_states",
             "test_graphene_geometry", "test_graphene_points", "test_graphene_analytic_and_symmetry",
             "test_graphene_torus_vs_bloch", "test_dirac_velocity", "test_graphene_mass_gap",
             "test_graphene_dos", "test_monoatomic_ring", "test_monoatomic_sound_velocity",
             "test_diatomic_ring_vs_bloch_vs_analytic", "test_diatomic_special_points",
             "test_electron_phonon_mapping", "test_heat_capacity_limits", "test_phonon_dos_vs_analytic"]
    for name in order:
        globals()[name]()
    print(f"\nAll {n_pass} checks passed.")
