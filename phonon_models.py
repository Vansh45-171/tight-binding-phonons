"""
Lattice vibrations (phonons) of 1D harmonic chains.

Conventions: hbar = k_B = 1; unit-cell length a = 1.
Equations of motion: m_i u_i'' = -sum_j Phi_ij u_j. Dividing by sqrt(m_i m_j) gives the
dynamical matrix D whose eigenvalues are omega^2.

As with the electronic models, each system is computed two independent ways:
Bloch dynamical matrix D(k) and a real-space ring, and compared in tests.py.
"""
import numpy as np


def monoatomic_omega(k, K=1.0, m=1.0, a=1.0):
    """omega(k) = 2 sqrt(K/m) |sin(k a / 2)|."""
    return 2.0 * np.sqrt(K / m) * np.abs(np.sin(np.asarray(k, float) * a / 2.0))


def ring_dynamical_matrix(masses, bonds):
    """Dynamical matrix of atoms on a ring. Bond i (spring constant bonds[i]) joins
    atom i and atom (i+1) mod M. Needs M >= 3."""
    masses = np.asarray(masses, float)
    M = len(masses)
    Phi = np.zeros((M, M))
    for i in range(M):
        j = (i + 1) % M
        K = bonds[i]
        Phi[i, i] += K
        Phi[j, j] += K
        Phi[i, j] -= K
        Phi[j, i] -= K
    s = np.sqrt(masses)
    return Phi / np.outer(s, s)


def omegas_from_matrix(D):
    """omega = sqrt(eigenvalues of D); tiny negative round-off at the zero mode is clipped."""
    w2 = np.linalg.eigvalsh(D)
    return np.sqrt(np.clip(w2, 0.0, None))


def diatomic_ring(N, m1, m2, K1, K2):
    """Real-space ring of N cells: atoms A0 B0 A1 B1 ... with masses m1, m2.
    Springs: A_n-B_n = K1 (intra-cell), B_n-A_{n+1} = K2 (inter-cell)."""
    masses = np.tile([m1, m2], N)
    bonds = np.tile([K1, K2], N)
    return ring_dynamical_matrix(masses, bonds)


def diatomic_dynamical_k(k, m1, m2, K1, K2):
    """Bloch dynamical matrix of the diatomic chain (cell length 1)."""
    k = np.asarray(k, float)
    D = np.zeros(k.shape + (2, 2), complex)
    D[..., 0, 0] = (K1 + K2) / m1
    D[..., 1, 1] = (K1 + K2) / m2
    off = -(K1 + K2 * np.exp(-1j * k)) / np.sqrt(m1 * m2)
    D[..., 0, 1] = off
    D[..., 1, 0] = np.conj(off)
    return D


def diatomic_omega(k, m1, m2, K1, K2):
    """Both branches, shape (..., 2): [acoustic, optical]."""
    w2 = np.linalg.eigvalsh(diatomic_dynamical_k(k, m1, m2, K1, K2))
    return np.sqrt(np.clip(w2, 0.0, None))


def diatomic_omega_analytic(k, m1, m2, K):
    """Closed form for equal springs K1 = K2 = K:
    w^2 = K(1/m1+1/m2) -+ K sqrt((1/m1+1/m2)^2 - 4 sin^2(k/2)/(m1 m2))."""
    k = np.asarray(k, float)
    s = 1.0 / m1 + 1.0 / m2
    root = np.sqrt(np.clip(s**2 - 4.0 * np.sin(k / 2.0) ** 2 / (m1 * m2), 0.0, None))
    w2_ac = K * (s - root)
    w2_op = K * (s + root)
    return np.stack([np.sqrt(np.clip(w2_ac, 0, None)), np.sqrt(w2_op)], axis=-1)


# ----------------------------------------------------------------------------
# Thermodynamics from the phonon spectrum
# ----------------------------------------------------------------------------
def mode_heat_capacity(omega, T):
    """Heat capacity (units of k_B) of one harmonic oscillator:
    C = x^2 e^x / (e^x - 1)^2, x = omega / T."""
    x = np.asarray(omega, float) / T
    out = np.zeros_like(x)
    mask = (x > 0) & (x < 600)
    xm = x[mask]
    out[mask] = xm**2 * np.exp(-xm) / np.expm1(-xm) ** 2
    return out


def heat_capacity_per_atom(omegas, n_atoms, temperatures):
    """C_V per atom (units of k_B) = sum over modes of C_mode / n_atoms.
    The k = 0 acoustic mode (omega = 0, a rigid translation) is excluded."""
    w = np.asarray(omegas, float).ravel()
    w = w[w > 1e-9]
    return np.array([mode_heat_capacity(w, T).sum() / n_atoms for T in temperatures])
