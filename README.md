# Tight-Binding Band Structures and Phonons in Low-Dimensional Lattices

**Author:** Vansh Chandak, B.Tech Engineering Physics, NIT Calicut

A computational study of how waves move through periodic lattices, covering both the **electrons**
(tight-binding models: 1D chain, SSH chain, graphene) and the **lattice vibrations**
(harmonic chains: monoatomic and diatomic). Every system is solved **two independent ways**,
in k-space with Bloch's theorem and in real space on a finite ring/torus, and the two answers are compared
to machine precision. All results are checked against analytic formulas in an automated test suite (20 checks).

## Highlights
- Electronic bands of a 1D chain, a dimerized (SSH) chain and graphene, from a Bloch Hamiltonian H(k).
- **SSH chain:** gap 2|t₁−t₂|, topological winding number, and exactly two localized zero-energy edge states
  (energy < 1e-12, 99.99 % of the weight within 5 cells of the ends) when t₁ < t₂.
- **Graphene:** Dirac points at K, isotropic linear cone with v_F = 3ta/2 (checked numerically to 1e-4),
  van Hove peaks at |E| = t (found at 0.998 t), and a gap 2Δ at K when a sublattice mass Δ is added.
- **Phonons:** acoustic and optical branches of a diatomic chain, the gap between them,
  and the heat capacity C_V(T), which reaches the Dulong–Petit value at high T and the 1D Debye law (linear in T) at low T.
- **Electron–phonon bridge:** the phonon dynamical matrix of a uniform chain equals (K/m)(2 + H_TB/t), and a dimerized
  chain with equal masses has phonon bands identical to the SSH electron bands (up to a shift). Shown and tested exactly.

## Contents
1. [Models and theory](#1-models-and-theory)
2. [Method](#2-method)
3. [Results](#3-results)
4. [Validation](#4-validation)
5. [How to run](#5-how-to-run)
6. [Repository structure](#6-repository-structure)
7. [Limitations and extensions](#7-limitations-and-extensions)
8. [References](#8-references)

---

## 1. Models and theory

**Units.** ħ = k_B = 1. Electron energies are in units of the hopping amplitude t. Phonon frequencies are in
units of √(K/m). Unit-cell length a = 1 for 1D models. For graphene, a is the C–C distance (lattice constant √3 a).

### 1.1 Tight-binding in one dimension
Electrons hop between neighbouring sites with amplitude −t:

$$H = -t \sum_n \left( |n\rangle\langle n+1| + \text{h.c.} \right)$$

Bloch's theorem gives plane-wave eigenstates and the band

$$E(k) = -2t\cos(ka), \qquad \text{bandwidth } 4t, \qquad m^* = \frac{\hbar^2}{2ta^2}\ \text{at the band bottom.}$$

### 1.2 The SSH (dimerized) chain
Two sites per cell (A, B), intra-cell hopping t₁ and inter-cell hopping t₂. In k-space

$$H(k)=\begin{pmatrix}0 & h(k)\\ h^*(k) & 0\end{pmatrix},\quad h(k)=t_1+t_2e^{-ik},\quad E(k)=\pm|h(k)|=\pm\sqrt{t_1^2+t_2^2+2t_1t_2\cos k}.$$

- The gap is **2|t₁−t₂|** (at k = π) and closes at t₁ = t₂.
- The winding number of h(k) around the origin is 0 for t₁ > t₂ (trivial) and ±1 for t₁ < t₂ (topological).
- In a finite open chain with t₁ < t₂, there are two **zero-energy edge states**. The state at the left end lives
  on sublattice A with amplitude on cell n proportional to (−t₁/t₂)ⁿ, so its weight on the first site is 1 − (t₁/t₂)².
  For t₁/t₂ = 0.4 this is 0.84, as seen in the figure below.
- This is the standard 1D model of polyacetylene (Su–Schrieffer–Heeger).

### 1.3 Graphene
Honeycomb lattice, two atoms (A, B) per cell, nearest-neighbour hopping −t. Each A atom has three B neighbours at
vectors δ₁, δ₂, δ₃. With the structure factor f(k) = Σⱼ exp(i k·δⱼ),

$$H(\mathbf k)=\begin{pmatrix}\Delta & -t f(\mathbf k)\\ -t f^*(\mathbf k) & -\Delta\end{pmatrix},\qquad E(\mathbf k)=\pm\sqrt{\Delta^2+t^2|f(\mathbf k)|^2},$$

$$|f|^2 = 3 + 2\cos(\mathbf k\cdot\mathbf a_1) + 2\cos(\mathbf k\cdot\mathbf a_2) + 2\cos(\mathbf k\cdot(\mathbf a_1-\mathbf a_2)).$$

- For Δ = 0, f(K) = 0 at the corners of the hexagonal Brillouin zone, so the two bands touch at **Dirac points**.
  Near K, E ≈ ±ħ v_F |q| with **v_F = 3ta/2ħ**. The cone is linear and isotropic.
- Special energies: E = ±3t at Γ, E = ±t at M, E = 0 at K.
- A sublattice potential Δ ≠ 0 (inversion symmetry broken, as in hexagonal boron nitride) opens a gap **2Δ** at K.
  This is the simplest model of how a semi-metal turns into a semiconductor.

### 1.4 Lattice vibrations (phonons)
Atoms of mass m joined by springs K. Newton's equations m_i ü_i = −Σ_j Φ_ij u_j become, for plane waves, an eigenvalue
problem for the **dynamical matrix** D = Φ/√(m_i m_j) with eigenvalues ω².

- **Monoatomic chain:** ω(k) = 2√(K/m) |sin(ka/2)|. Sound velocity √(K/m)·a, maximum frequency 2√(K/m).
- **Diatomic chain** (masses m₁, m₂, equal springs K): 

$$\omega_\pm^2 = K\left(\frac1{m_1}+\frac1{m_2}\right) \pm K\sqrt{\left(\frac1{m_1}+\frac1{m_2}\right)^2-\frac{4\sin^2(ka/2)}{m_1m_2}}$$

  giving an **acoustic** branch (ω → 0 at k = 0) and an **optical** branch. At the zone edge they are
  √(2K/m_heavy) and √(2K/m_light), so a **frequency gap** opens whenever m₁ ≠ m₂ and closes for identical masses.
- **Heat capacity:** each mode is a quantum harmonic oscillator, C_V = Σ_modes x²eˣ/(eˣ−1)², x = ħω/k_BT.
  The sum over the computed spectrum gives the full temperature dependence. At low T only the acoustic modes
  contribute and C_V/N = (π/3) k_BT/(ħ√(K/m)) for the monoatomic chain, the 1D Debye law, which is linear in T.

### 1.5 The link between electrons and phonons
For a uniform chain the dynamical matrix is D = (K/m)(2·1 − A), where A is the neighbour (adjacency) matrix,
and the tight-binding Hamiltonian is H = −tA. Therefore

$$\omega^2 = \frac{K}{m}\left(2 + \frac{E}{t}\right).$$

For the dimerized chain with equal masses, ω² = [(K₁+K₂) + E_SSH]/m with t₁ = K₁, t₂ = K₂ (taking the two bands as ∓).
So the **same mathematics** (a periodic hopping matrix) describes electrons and lattice vibrations.

---

## 2. Method

Each model is implemented twice, in separate code paths, and the two are compared:

| | k-space (Bloch) | real space |
|---|---|---|
| electrons | small 2×2 matrix H(k), diagonalized at each k with `numpy.linalg.eigvalsh` | full Hamiltonian of a finite **ring** (1D, SSH) or **torus** (graphene), diagonalized directly |
| phonons | 2×2 matrix D(k) | full dynamical matrix of a ring of atoms |

For a finite ring/torus with periodic boundaries, the allowed momenta are k = 2πn/N (1D) or
k = (m₁/N₁)b₁ + (m₂/N₂)b₂ (graphene). The real-space eigenvalues must equal the union of the Bloch eigenvalues at those k.
A bug in either code path would break this equality. Open chains are used for the SSH edge states.

Band structures are plotted along the path Γ → M → K → Γ. The density of states is a histogram over a uniform
1000×1000 sampling of the Brillouin zone. The heat capacity uses 20,000 k-points per cell (40,000 modes for the diatomic chain).

---

## 3. Results

### 3.1 One-dimensional chain
![1D chain](figures/tb_chain.png)

The cosine band has width 4t, and its curvature at the bottom gives the effective mass m* = 1/(2ta²).

### 3.2 SSH chain: gap, topology and edge states
![SSH bands](figures/ssh_bands.png)

The gap is 2|t₁−t₂| and closes at t₁ = t₂, where the winding number jumps from 0 to 1.

![SSH edge states](figures/ssh_edge_states.png)

*Left:* spectrum of an open 30-cell chain versus t₁/t₂. Two states (red) sit at E = 0 for t₁ < t₂ and merge into the bands
for t₁ > t₂. *Right:* for t₁/t₂ = 0.4 the two zero modes (|E| ≈ 1e-12) are localized at the two ends, on sublattice A at the
left and sublattice B at the right, with 99.99 % of their weight within 5 cells of an edge.

### 3.3 Graphene
![Graphene bands](figures/graphene_bands.png)

Bands along Γ–M–K–Γ: the bandwidth is 6t, E(M) = ±t and the bands touch only at K.

![Graphene 3D](figures/graphene_3d.png)
![Dirac cone](figures/graphene_dirac_cone.png)

The constant-energy contours around K are circles, so the cone is isotropic. A fit over |q a| < 0.15 gives a slope of
1.496 t·a, about 0.25 % below the exact 3ta/2 = 1.5 ta, because of trigonal warping inside the fit window. Evaluated at
|q a| = 1e-5, the numerical slope agrees with 1.5 ta to better than 1e-4 in all tested directions.
For t = 2.7 eV and a = 1.42 Å this gives v_F ≈ 8.7×10⁵ m/s, which is close to the experimental value of about 10⁶ m/s.

![Graphene DOS](figures/graphene_dos.png)

The DOS vanishes linearly at the Dirac point (E = 0) and has van Hove singularities at |E| = t (peak found at 0.998 t),
where the saddle points at M sit.

![Mass gap](figures/graphene_mass_gap.png)

With a sublattice mass Δ = 0.4 t the gap at K is 0.8 t = 2Δ, and this is the global minimum gap. The Dirac cone has become a
massive (semiconductor-like) band edge.

### 3.4 Phonons
![Monoatomic chain](figures/phonon_monoatomic.png)

The monoatomic chain has a linear (sound-wave) region at small k and a maximum 2√(K/m) at the zone edge. The numerical DOS
matches (2/π)/√(ω_max² − ω²) with a van Hove singularity at the maximum.

![Diatomic chain](figures/phonon_diatomic.png)

For m₂/m₁ = 4 (K₁ = K₂ = 1) the acoustic branch ends at 0.7071 = √(2K/m₂), the optical branch starts at 1.4142 = √(2K/m₁)
and reaches 1.5811 = √(2K(1/m₁ + 1/m₂)) at k = 0. For m₁ = m₂ the gap vanishes (the diatomic chain is just a
folded monoatomic chain).

![Heat capacity](figures/phonon_heat_capacity.png)

At high T the heat capacity reaches k_B per atom (0.99995 for the monoatomic and 0.999997 for the diatomic chain at T = 200).
At T = 0.02 the numerical C_V is within 0.2 % of (π/3)T for the monoatomic chain and within 0.1 % of the corresponding
diatomic 1D Debye expression, i.e. it is linear in T, as expected in one dimension (in 3D it would be ∝ T³).

### 3.5 Electrons and phonons share the same band structure
![Bridge](figures/bridge_electrons_phonons.png)

Left: the tight-binding cosine band and the shifted phonon ω² of a uniform chain are the same curve. Right: the SSH bands and the
shifted ω² bands of a dimerized chain (equal masses, K₁ = 1, K₂ = 0.5) lie on top of each other.

---

## 4. Validation

`python tests.py` runs 20 checks. All pass.

![Validation](figures/validation_ring_vs_bloch.png)

Real-space diagonalization and Bloch solutions agree to ~1e-15 (1D chain, SSH ring), 1e-14 (graphene torus with 128 sites).
The phonon ring agrees to 4e-8, which is the square-root of numerical zero (1e-15) at the k = 0 acoustic mode, not a real discrepancy.

| Area | What is checked |
|---|---|
| 1D chain | ring eigenvalues = −2t cos k (two parameter sets); bandwidth 4t; band-bottom curvature t |
| SSH | ring = Bloch = ±\|t₁ + t₂e⁻ⁱᵏ\|; gap = 2\|t₁−t₂\| and closing at t₁ = t₂; winding number; exactly two localized zero modes iff t₁ < t₂ |
| Graphene geometry | aᵢ·bⱼ = 2πδᵢⱼ; \|δ\| = a; bond vectors consistent with lattice vectors |
| Graphene bands | E = 0 at K and K′; ±3t at Γ; ±t at M; matrix diagonalization = closed form; electron–hole symmetry; periodicity in reciprocal lattice; E(k) = E(−k) |
| Graphene torus | real-space torus (up to 72 sites, with and without mass term) = Bloch eigenvalues at allowed k |
| Dirac cone | isotropic, v_F = 3ta/2 for two (t, a) pairs and three directions |
| Mass term | gap 2Δ at K and it is the global minimum gap |
| Graphene DOS | normalized to 2 states per cell; van Hove peak at \|E\| = t; small near E = 0; no states beyond 3t |
| Phonons (monoatomic) | ring = 2√(K/m)\|sin(k/2)\|; sound velocity; maximum frequency |
| Phonons (diatomic) | ring = Bloch = closed form; ω_ac(0) = 0; optical top; zone-edge gap values; gap closes for equal masses; acoustic sound speed |
| Electron–phonon mapping | D = (K/m)(2 + H/t) exactly; dimerized-chain ω² = ((K₁+K₂) ∓ E_SSH)/m |
| Thermodynamics | C_V → k_B per atom at high T; C_V = (π/3)T/ω₀ (mono) and the diatomic analogue at low T |
| Phonon DOS | histogram = (2/π)/√(ω_max² − ω²) |

---

## 5. How to run

```bash
pip install -r requirements.txt
python tests.py       # 20 validation checks, a few seconds
python run_all.py     # regenerates all figures and results.json, under a minute
```
Python 3.9 or newer. Dependencies: NumPy and Matplotlib.

## 6. Repository structure
```
tb_models.py        tight-binding models: chain, SSH, graphene (Bloch and real space), DOS, k-paths
phonon_models.py    harmonic chains: monoatomic, diatomic (Bloch and real space), heat capacity
tests.py            validation suite (20 checks)
run_all.py          generates figures/ and results.json
results.json        key numbers quoted above
figures/            all plots
```

## 7. Limitations and extensions

**Limitations**
- Electronic models are single-orbital, nearest-neighbour only, non-interacting and spinless. Real graphene also has
  next-nearest-neighbour hopping t′ ≈ −0.1t (which breaks the electron–hole symmetry seen here) and spin–orbit coupling (tiny).
- Phonons are harmonic and one-dimensional. There is no anharmonicity, thermal expansion or heat conduction, and no
  transverse or 2D/3D modes. The heat capacity here is for a 1D chain (C_V ∝ T at low T), not for a real 3D crystal.
- No fitting to real materials. Numbers such as v_F ≈ 8.7×10⁵ m/s are order-of-magnitude comparisons using t = 2.7 eV.
- The DOS is a histogram, so it is noisy near singularities. The Dirac-velocity fit window includes a small amount of
  trigonal warping.

**Possible extensions**
- Next-nearest-neighbour hopping in graphene; the Haldane model (topological bands with a Chern number)
- Graphene nanoribbons and their zigzag edge states, the 2D relative of the SSH edge states
- Phonons of graphene (2D, with in-plane and out-of-plane modes)
- Electron–phonon coupling: the Peierls instability, which is why a dimerized (SSH) chain can be favourable

## 8. References
1. N. W. Ashcroft and N. D. Mermin, *Solid State Physics* (1976).
2. C. Kittel, *Introduction to Solid State Physics*.
3. W. P. Su, J. R. Schrieffer and A. J. Heeger, Phys. Rev. Lett. **42**, 1698 (1979).
4. P. R. Wallace, Phys. Rev. **71**, 622 (1947).
5. A. H. Castro Neto *et al.*, Rev. Mod. Phys. **81**, 109 (2009).
6. J. K. Asbóth, L. Oroszlány and A. Pályi, *A Short Course on Topological Insulators*, Springer (2016).
