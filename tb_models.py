"""
Tight-binding models: 1D chain, SSH (dimerized) chain, graphene.

Conventions
-----------
hbar = 1. Energies are in units of the hopping amplitude t (set t = 1 for
dimensionless results). Lengths: 1D models use unit-cell length a = 1;
graphene uses a = nearest-neighbour (C-C) distance, so the lattice constant
is sqrt(3)*a.

Every model is built in two independent ways, which are compared in tests.py:
  (1) Bloch Hamiltonian H(k)  (small matrix, diagonalized for each k)
  (2) real-space Hamiltonian on a finite periodic ring/torus
"""
import numpy as np

SQ3 = np.sqrt(3.0)


# ----------------------------------------------------------------------------
# 1D monoatomic chain:  E(k) = eps0 - 2 t cos(k a)
# ----------------------------------------------------------------------------
def chain_energy(k, t=1.0, eps0=0.0, a=1.0):
    """Analytic band of a 1D chain with one orbital per site."""
    return eps0 - 2.0 * t * np.cos(np.asarray(k, float) * a)


def chain_ring_hamiltonian(N, t=1.0, eps0=0.0):
    """Real-space Hamiltonian of N sites on a ring (periodic boundary). N >= 3."""
    H = eps0 * np.eye(N)
    for i in range(N):
        j = (i + 1) % N
        H[i, j] -= t
        H[j, i] -= t
    return H


# ----------------------------------------------------------------------------
# SSH chain: two sites per cell, intra-cell hopping t1, inter-cell hopping t2
# ----------------------------------------------------------------------------
def ssh_bloch(k, t1, t2):
    """Bloch Hamiltonian H(k) = [[0, h], [h*, 0]],  h(k) = t1 + t2 exp(-ik)."""
    k = np.asarray(k, float)
    h = t1 + t2 * np.exp(-1j * k)
    H = np.zeros(k.shape + (2, 2), complex)
    H[..., 0, 1] = h
    H[..., 1, 0] = np.conj(h)
    return H


def ssh_bands(k, t1, t2):
    """Both bands, shape (..., 2), ascending: E = -|h|, +|h|."""
    return np.linalg.eigvalsh(ssh_bloch(k, t1, t2))


def ssh_real_space(N, t1, t2, periodic=False):
    """Real-space SSH chain of N unit cells (2N sites), ordering A0 B0 A1 B1 ...
    periodic=False -> open chain (edge states possible); True -> ring (N >= 3)."""
    M = 2 * N
    H = np.zeros((M, M))
    for n in range(N):
        a_, b_ = 2 * n, 2 * n + 1
        H[a_, b_] = H[b_, a_] = t1
        if n < N - 1:
            H[b_, 2 * n + 2] = H[2 * n + 2, b_] = t2
    if periodic:
        H[M - 1, 0] = H[0, M - 1] = t2
    return H


def ssh_winding(t1, t2, nk=4001):
    """Winding number of h(k) = t1 + t2 exp(-ik) around the origin, k in [-pi, pi].
    Returns +-1 (topological, t2 > t1; sign is a convention) or 0 (trivial, t1 > t2).
    Undefined (gap closes) at t1 == t2."""
    k = np.linspace(-np.pi, np.pi, nk)
    phase = np.unwrap(np.angle(t1 + t2 * np.exp(-1j * k)))
    return int(np.round((phase[-1] - phase[0]) / (2 * np.pi)))


# ----------------------------------------------------------------------------
# Graphene: honeycomb lattice, nearest-neighbour hopping t, optional sublattice
# mass term +-mass (broken inversion symmetry, e.g. hBN-like)
# ----------------------------------------------------------------------------
def lattice_vectors(a=1.0):
    a1 = a * np.array([SQ3, 0.0])
    a2 = a * np.array([SQ3 / 2.0, 1.5])
    return a1, a2


def reciprocal_vectors(a=1.0):
    """Satisfy a_i . b_j = 2 pi delta_ij."""
    b1 = np.array([2 * np.pi / (SQ3 * a), -2 * np.pi / (3 * a)])
    b2 = np.array([0.0, 4 * np.pi / (3 * a)])
    return b1, b2


def nn_vectors(a=1.0):
    """Vectors from an A atom to its three B neighbours."""
    return a * np.array([[SQ3 / 2.0, 0.5], [-SQ3 / 2.0, 0.5], [0.0, -1.0]])


def high_symmetry_points(a=1.0):
    return {
        "G": np.array([0.0, 0.0]),
        "M": np.array([np.pi / (SQ3 * a), np.pi / (3 * a)]),
        "K": np.array([4 * np.pi / (3 * SQ3 * a), 0.0]),
    }


def graphene_f(kx, ky, a=1.0):
    """Structure factor f(k) = sum_j exp(i k . delta_j)."""
    kx, ky = np.broadcast_arrays(np.asarray(kx, float), np.asarray(ky, float))
    d = nn_vectors(a)
    return sum(np.exp(1j * (kx * d[j, 0] + ky * d[j, 1])) for j in range(3))


def graphene_bloch(kx, ky, t=1.0, mass=0.0, a=1.0):
    """H(k) = [[ mass, -t f ], [ -t f*, -mass ]]."""
    f = graphene_f(kx, ky, a)
    H = np.zeros(f.shape + (2, 2), complex)
    H[..., 0, 0] = mass
    H[..., 1, 1] = -mass
    H[..., 0, 1] = -t * f
    H[..., 1, 0] = -t * np.conj(f)
    return H


def graphene_bands(kx, ky, t=1.0, mass=0.0, a=1.0):
    """Both bands by diagonalizing H(k); shape (..., 2) ascending."""
    return np.linalg.eigvalsh(graphene_bloch(kx, ky, t, mass, a))


def graphene_bands_analytic(kx, ky, t=1.0, mass=0.0, a=1.0):
    """E = -+ sqrt(mass^2 + t^2 |f|^2); shape (..., 2)."""
    f = graphene_f(kx, ky, a)
    E = np.sqrt(mass**2 + (t * np.abs(f)) ** 2)
    return np.stack([-E, E], axis=-1)


def k_path(points, n_per_segment=200):
    """Straight-line path through a list of 2D k-points.
    Returns (k array (n,2), cumulative distance x (n,), tick positions)."""
    pts = [np.asarray(p, float) for p in points]
    ks, xs, ticks, x0 = [], [], [0.0], 0.0
    for i in range(len(pts) - 1):
        p, q = pts[i], pts[i + 1]
        length = np.linalg.norm(q - p)
        s = np.linspace(0, 1, n_per_segment, endpoint=(i == len(pts) - 2))
        ks.append(p + np.outer(s, q - p))
        xs.append(x0 + s * length)
        x0 += length
        ticks.append(x0)
    return np.vstack(ks), np.concatenate(xs), ticks


def graphene_torus(N1, N2, t=1.0, mass=0.0):
    """Real-space graphene on an N1 x N2 torus (2*N1*N2 sites).
    A(i,j) is bonded to B(i,j), B(i-1,j), B(i,j-1)  [from delta_1, delta_2, delta_3]."""
    M = 2 * N1 * N2

    def A(i, j):
        return 2 * ((i % N1) * N2 + (j % N2))

    H = np.zeros((M, M))
    for i in range(N1):
        for j in range(N2):
            a_ = A(i, j)
            H[a_, a_] += mass
            H[a_ + 1, a_ + 1] -= mass
            for bi, bj in ((i, j), (i - 1, j), (i, j - 1)):
                b_ = A(bi, bj) + 1
                H[a_, b_] -= t
                H[b_, a_] -= t
    return H


def torus_bloch_eigenvalues(N1, N2, t=1.0, mass=0.0, a=1.0):
    """Sorted eigenvalues from Bloch Hamiltonians at the allowed torus momenta
    k = (m1/N1) b1 + (m2/N2) b2."""
    b1, b2 = reciprocal_vectors(a)
    m1, m2 = np.meshgrid(np.arange(N1), np.arange(N2), indexing="ij")
    k = (m1.ravel()[:, None] / N1) * b1 + (m2.ravel()[:, None] / N2) * b2
    E = graphene_bands(k[:, 0], k[:, 1], t, mass, a)
    return np.sort(E.ravel())


def graphene_dos(t=1.0, mass=0.0, n=1000, bins=400, a=1.0):
    """Density of states per unit cell (normalized to 2 states per cell) from a
    uniform n x n sampling of the Brillouin zone. Returns (energies, dos)."""
    b1, b2 = reciprocal_vectors(a)
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u, indexing="ij")
    kx = U * b1[0] + V * b2[0]
    ky = U * b1[1] + V * b2[1]
    f = graphene_f(kx, ky, a)
    E = np.sqrt(mass**2 + (t * np.abs(f)) ** 2).ravel()
    allE = np.concatenate([-E, E])
    lim = 3.0 * t + 0.1
    hist, edges = np.histogram(allE, bins=bins, range=(-lim, lim))
    width = edges[1] - edges[0]
    dos = 2.0 * hist / (allE.size * width)
    return 0.5 * (edges[1:] + edges[:-1]), dos
