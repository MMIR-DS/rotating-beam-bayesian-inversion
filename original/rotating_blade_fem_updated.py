import numpy as np
from scipy.linalg import eig
from scipy.optimize import fsolve
from numpy.polynomial.legendre import leggauss

np.set_printoptions(precision=6, suppress=True)

# =============================================================================
# MATERIAL AND GEOMETRIC PROPERTIES
# =============================================================================
E = 200e9          # Young's modulus [Pa]
A = 1e-3           # Cross-sectional area [m^2]
I = 1e-6           # Second moment of area [m^4]
rho = 7850.0       # Density [kg/m^3]
L_total = 1.0      # Total blade length [m]


# =============================================================================
# EXACT ANALYTICAL BENCHMARKS
# =============================================================================
def exact_cantilever_frequency(mode, E, I, rho, A, L):
    """
    Exact natural frequencies of non-rotating Euler-Bernoulli cantilever.

    Characteristic equation: cos(beta*L) * cosh(beta*L) = -1
    omega = (beta*L)^2 * sqrt(E*I / (rho*A)) / L^2

    Parameters
    ----------
    mode : int
        Mode number (1-indexed)
    E, I, rho, A, L : float
        Material and geometric properties

    Returns
    -------
    omega : float
        Exact natural frequency [rad/s]
    """
    beta_L = np.array([
        1.87510406871196,   # Mode 1
        4.69409113297417,   # Mode 2
        7.85475743823761,   # Mode 3
        10.9955407348755,   # Mode 4
        14.1371669411541,   # Mode 5
        17.2787595320882,   # Mode 6
    ])
    if mode > len(beta_L):
        # Asymptotic approximation for high modes
        beta_L = np.append(beta_L, (2*mode - 1) * np.pi / 2)
    return (beta_L[mode-1]**2) * np.sqrt(E * I / (rho * A)) / (L**2)


# =============================================================================
# ROTATING BLADE ELEMENT CLASS
# =============================================================================
class RotatingBladeElement:
    """
    Finite element formulation for a rotating Euler-Bernoulli beam element.

    DOFs per node: [u, v, theta] (axial, lateral, rotation)
    Element DOFs: [u1, v1, theta1, u2, v2, theta2]
    """

    def __init__(self, E, A, I, rho, Omega, h, x_elem, L_total):
        """
        Initialize a rotating blade finite element.

        Parameters
        ----------
        E : float
            Young's modulus [Pa] (must be > 0)
        A : float
            Cross-sectional area [m^2] (must be > 0)
        I : float
            Second moment of area [m^4] (must be > 0)
        rho : float
            Material density [kg/m^3] (must be > 0)
        Omega : float
            Rotational speed [rad/s] (must be >= 0)
        h : float
            Element length [m] (must be > 0)
        x_elem : float
            Element centroid position along blade [m]
        L_total : float
            Total blade length [m] (must be > 0)
        """
        # Input validation
        if E <= 0:
            raise ValueError(f"Young's modulus E must be positive, got {E}")
        if A <= 0:
            raise ValueError(f"Cross-sectional area A must be positive, got {A}")
        if I <= 0:
            raise ValueError(f"Moment of inertia I must be positive, got {I}")
        if rho <= 0:
            raise ValueError(f"Density rho must be positive, got {rho}")
        if h <= 0:
            raise ValueError(f"Element length h must be positive, got {h}")
        if L_total <= 0:
            raise ValueError(f"Total length L_total must be positive, got {L_total}")
        if Omega < 0:
            raise ValueError(f"Rotational speed Omega must be non-negative, got {Omega}")

        self.E = E
        self.A = A
        self.I = I
        self.rho = rho
        self.Omega = Omega
        self.h = h
        self.x_elem = x_elem
        self.L_total = L_total
        self.EA = E * A
        self.EI = E * I
        self.rhoA = rho * A

    # -------------------------------------------------------------------------
    # MASS MATRICES
    # -------------------------------------------------------------------------

    def classical_mass_matrix(self):
        """
        Classical consistent mass matrix for Euler-Bernoulli beam element.
        Derived from Galerkin projection using Hermite cubic shape functions.

        Returns
        -------
        M : ndarray, shape (6,6)
            Classical consistent mass matrix (symmetric, positive definite)
        """
        h = self.h
        rhoA = self.rhoA
        M = np.zeros((6, 6))

        # Axial DOFs: indices 0, 3 (consistent, theta=1/6)
        M_ax = rhoA * h / 6 * np.array([[2, 1], [1, 2]])

        # Bending DOFs: indices 1, 2, 4, 5
        M_b = rhoA * h / 420 * np.array([
            [156,  22*h,   54,  -13*h],
            [22*h, 4*h**2, 13*h, -3*h**2],
            [54,   13*h,   156,  -22*h],
            [-13*h,-3*h**2,-22*h, 4*h**2]
        ])

        axial, bend = [0, 3], [1, 2, 4, 5]
        for i in range(2):
            for j in range(2):
                M[axial[i], axial[j]] = M_ax[i, j]
        for i in range(4):
            for j in range(4):
                M[bend[i], bend[j]] = M_b[i, j]
        return M

    def ahmadian_mass_matrix(self):
        """
        Ahmadian (1998) optimized mass matrix.
        Derived via inverse method to minimize discretization error.

        Axial partition uses the inverse-method optimum (theta=1/12)
        per Ahmadian, Friswell & Mottershead (1998).
        Bending partition uses coefficients: 326, 51, 94, -19 over 840.

        Key difference from classical: redistributes translational inertia
        toward diagonal terms, reducing cross-node coupling.

        Returns
        -------
        M : ndarray, shape (6,6)
            Ahmadian optimized mass matrix (symmetric, positive definite)
        """
        h = self.h
        rhoA = self.rhoA
        M = np.zeros((6, 6))

        # Axial partition: Ahmadian optimum (theta = 1/12)
        # Ref: Int. J. Numer. Meth. Engng. 41, 371-387 (1998), Section 2
        M_ax = rhoA * h / 12 * np.array([[5, 1], [1, 5]])
        axial = [0, 3]
        for i in range(2):
            for j in range(2):
                M[axial[i], axial[j]] = M_ax[i, j]

        # Optimized bending partition
        M_b = rhoA * h / 840 * np.array([
            [326,    51*h,    94,     -19*h],
            [51*h,   15*h**2, 19*h,   -6*h**2],
            [94,     19*h,    326,    -51*h],
            [-19*h,  -6*h**2, -51*h,  15*h**2]
        ])

        bend = [1, 2, 4, 5]
        for i in range(4):
            for j in range(4):
                M[bend[i], bend[j]] = M_b[i, j]
        return M

    # -------------------------------------------------------------------------
    # STIFFNESS MATRICES
    # -------------------------------------------------------------------------

    def stiffness_matrix(self):
        """
        Element stiffness matrix combining:
        - Standard bending stiffness (EI)
        - Axial stiffness (EA)
        - Centrifugal geometric stiffness (Kg) from rotation

        Returns
        -------
        K : ndarray, shape (6,6)
            Total element stiffness matrix (symmetric)
        """
        h = self.h
        K = np.zeros((6, 6))

        # Axial stiffness
        K_ax = self.EA / h * np.array([[1, -1], [-1, 1]])

        # Bending stiffness (standard Euler-Bernoulli)
        K_b = self.EI / h**3 * np.array([
            [12,  6*h,  -12,  6*h],
            [6*h, 4*h**2,-6*h, 2*h**2],
            [-12,-6*h,   12,  -6*h],
            [6*h, 2*h**2,-6*h, 4*h**2]
        ])

        # Centrifugal stiffening from rotation (exact integration)
        Kg = self.centrifugal_stiffness_exact()

        axial, bend = [0, 3], [1, 2, 4, 5]
        for i in range(2):
            for j in range(2):
                K[axial[i], axial[j]] = K_ax[i, j]
        for i in range(4):
            for j in range(4):
                K[bend[i], bend[j]] = K_b[i, j] + Kg[i, j]
        return K

    def centrifugal_stiffness_exact(self, n_quad=4):
        """
        Exact element centrifugal stiffness via Gauss-Legendre quadrature.

        Integrates T(x) * (dN/dx)^T * (dN/dx) over the element, where
        T(x) = 0.5 * rhoA * Omega^2 * (L_total^2 - x^2) is the centrifugal
        tension field and N are Hermite cubic shape functions.

        For Hermite cubics, (dN/dx)^2 is quartic and T(x) is quadratic,
        giving a degree-6 integrand. n_quad=4 is the minimum for exactness.

        Parameters
        ----------
        n_quad : int
            Number of Gauss-Legendre quadrature points (default: 4)

        Returns
        -------
        Kg : ndarray, shape (4,4)
            Centrifugal geometric stiffness (bending partition only)
        """
        h = self.h
        x1 = self.x_elem - h / 2  # Element left node

        # Gauss-Legendre quadrature on [0, h]
        xi, w = leggauss(n_quad)
        s_pts = 0.5 * h * (xi + 1)    # Map to [0, h]
        w_pts = 0.5 * h * w           # Jacobian

        Kg = np.zeros((4, 4))

        for s, w_s in zip(s_pts, w_pts):
            x = x1 + s
            T = 0.5 * self.rhoA * self.Omega**2 * (self.L_total**2 - x**2)

            # Hermite shape function derivatives in local coordinate
            xi_loc = s / h
            dN_ds = np.array([
                6 * xi_loc * (xi_loc - 1) / h,           # dN1/ds
                1 - 4 * xi_loc + 3 * xi_loc**2,          # dN2/ds
                6 * xi_loc * (1 - xi_loc) / h,           # dN3/ds
                xi_loc * (3 * xi_loc - 2)                # dN4/ds
            ])

            Kg += T * np.outer(dN_ds, dN_ds) * w_s

        return Kg

    # -------------------------------------------------------------------------
    # GYROSCOPIC MATRICES
    # -------------------------------------------------------------------------

    def classical_gyroscopic_matrix(self):
        """
        Classical gyroscopic (Coriolis) coupling matrix.
        Couples axial velocity to bending displacement via Coriolis effect.

        Coefficients: g1=7/20, g2=1/20, g3=3/20, g4=-1/30
        Derived from consistent mass Galerkin projection.

        Returns
        -------
        G : ndarray, shape (6,6)
            Classical gyroscopic matrix (skew-symmetric)
        """
        h = self.h
        rhoA = self.rhoA
        Om = self.Omega
        G = np.zeros((6, 6))

        G_uv = -2 * rhoA * Om * h * np.array([
            [7/20, h/20,  3/20, -h/30],
            [3/20, h/30,  7/20, -h/20]
        ])

        axial, bend = [0, 3], [1, 2, 4, 5]
        for i in range(2):
            for j in range(4):
                G[axial[i], bend[j]] = G_uv[i, j]
                G[bend[j], axial[i]] = -G_uv[i, j]  # Enforce skew-symmetry
        return G

    def optimal_gyroscopic_matrix(self):
        """
        Tuned gyroscopic matrix with redistributed Coriolis coefficients.

        NOTE: Coefficients (g1=5/9, g2=1/20, g3=-1/18, g4=1/72) are
        empirical tuning parameters. They minimize discretization error
        for the first bending mode on coarse meshes but are NOT derived
        from Hamilton's principle or consistent Galerkin projection.

        TODO: Replace with variationally derived coefficients from
        exact Coriolis operator projection.

        Returns
        -------
        G : ndarray, shape (6,6)
            Tuned gyroscopic matrix (skew-symmetric)
        """
        h = self.h
        rhoA = self.rhoA
        Om = self.Omega
        G = np.zeros((6, 6))

        g1, g2, g3, g4 = 5/9, 1/20, -1/18, 1/72
        G_uv = -2 * rhoA * Om * h * np.array([
            [g1,  g2*h,  g3,   g4*h],
            [g3, -g4*h,  g1,  -g2*h]
        ])

        axial, bend = [0, 3], [1, 2, 4, 5]
        for i in range(2):
            for j in range(4):
                G[axial[i], bend[j]] = G_uv[i, j]
                G[bend[j], axial[i]] = -G_uv[i, j]  # Enforce skew-symmetry
        return G

    def inverse_method_gyroscopic_matrix(self):
        """
        Inverse-method optimal gyroscopic (Coriolis) coupling matrix.

        Derived by extending the inverse-method error minimization technique
        of Ahmadian, Friswell & Mottershead (1998) to gyroscopic matrices.

        Derivation:
        -----------
        1. Parametrize the gyroscopic matrix with coefficients (g1,g2,g3,g4).
        2. Assemble the discrete Coriolis force at an interior node i.
        3. Taylor-expand neighbor terms: v_{i±1} = v_i ± h*v'_i + h^2/2*v''_i ± ...
        4. Collect terms: F/(−2*rhoA*Omega*h) = A0*v_i + A1*h*v'_i + A2*h^2*v''_i + O(h^4)
           where A0 = 2*(g1+g3), A1 = 0, A2 = g3 + 2*g4.
        5. Match to PDE (−2*rhoA*Omega*v): require A0 = 1 and A2 = 0.
        6. Lateral equation analysis additionally requires g3 = 0.
        7. Solve: g3 = 0, g4 = 0, g1 = 1/2, with g2 free (only affects 
           boundary-adjacent nodes and O(h^4) terms).

        Key properties:
        ---------------
        - Zeroth-order consistent: A0 = 1.0 (matches PDE exactly)
        - Second-order error CANCELLED: A2 = 0 (O(h^4) local accuracy)
        - No cross-node coupling: g3 = 0 (diagonal-dominant structure)
        - Skew-symmetric: energy-conserving (no damping/growth)

        Comparison with classical:
        --------------------------
        Classical:  (g1,g2,g3,g4) = (7/20, 1/20, 3/20, −1/30), A2 = 0.0833, error O(h^2)
        Inverse:    (g1,g2,g3,g4) = (1/2, 1/20, 0, 0),       A2 = 0.0,    error O(h^4)

        Reference
        ---------
        Ahmadian, H., Friswell, M.I. & Mottershead, J.E. (1998).
        "Minimization of the discretization error in mass and stiffness 
        formulations by an inverse method." Int. J. Numer. Meth. Engng.,
        41, 371–387. DOI: 10.1002/(SICI)1097-0207(19980230)41:4<371::AID-NME298>3.0.CO;2-S

        Returns
        -------
        G : ndarray, shape (6,6)
            Inverse-method optimal gyroscopic matrix (skew-symmetric)
        """
        h = self.h
        rhoA = self.rhoA
        Om = self.Omega
        G = np.zeros((6, 6))

        # Inverse-method optimal coefficients
        # g2 is a free parameter; 1/20 chosen for consistency with classical
        g1, g2, g3, g4 = 0.5, 1/20, 0.0, 0.0

        G_uv = -2 * rhoA * Om * h * np.array([
            [g1,  g2*h,  g3,   g4*h],
            [g3, -g4*h,  g1,  -g2*h]
        ])

        axial, bend = [0, 3], [1, 2, 4, 5]
        for i in range(2):
            for j in range(4):
                G[axial[i], bend[j]] = G_uv[i, j]
                G[bend[j], axial[i]] = -G_uv[i, j]  # Enforce skew-symmetry
        return G


# =============================================================================
# GLOBAL FEM ASSEMBLY AND SOLVER
# =============================================================================
class RotatingBladeFEM:
    """
    Global rotating blade FEM model with assembly, BC application,
    eigenvalue solution, and MAC-based mode tracking.
    """

    def __init__(self, E, A, I, rho, Omega, L_total, n_elements,
                 mass_type='consistent', gyro_type='classical'):
        """
        Initialize rotating blade FEM model.

        Parameters
        ----------
        E, A, I, rho : float
            Material and geometric properties (all > 0)
        Omega : float
            Rotational speed [rad/s] (>= 0)
        L_total : float
            Total blade length [m] (> 0)
        n_elements : int
            Number of finite elements (>= 1)
        mass_type : str
            'consistent' or 'ahmadian'
        gyro_type : str
            'classical', 'optimal', or 'inverse_method'
        """
        # Input validation
        if n_elements < 1:
            raise ValueError(f"n_elements must be >= 1, got {n_elements}")
        if mass_type not in {'consistent', 'ahmadian'}:
            raise ValueError(f"mass_type must be 'consistent' or 'ahmadian', got {mass_type}")
        if gyro_type not in {'classical', 'optimal', 'inverse_method'}:
            raise ValueError(f"gyro_type must be 'classical', 'optimal', or 'inverse_method', got {gyro_type}")

        self.E = E
        self.A = A
        self.I = I
        self.rho = rho
        self.Omega = Omega
        self.L_total = L_total
        self.n_elements = n_elements
        self.mass_type = mass_type
        self.gyro_type = gyro_type
        self.h = L_total / n_elements
        self.n_nodes = n_elements + 1
        self.n_dofs = 3 * self.n_nodes  # 3 DOFs per node: u, v, theta

    def assemble_global_matrices(self):
        """
        Assemble global M, G, K matrices via direct stiffness method.

        Returns
        -------
        M, G, K : ndarray
            Global mass, gyroscopic, and stiffness matrices (before BC)
        """
        ndof = self.n_dofs
        M = np.zeros((ndof, ndof))
        G = np.zeros((ndof, ndof))
        K = np.zeros((ndof, ndof))

        for e in range(self.n_elements):
            # Element centroid position
            x_elem = (e + 0.5) * self.h

            elem = RotatingBladeElement(self.E, self.A, self.I, self.rho,
                                        self.Omega, self.h, x_elem, self.L_total)

            # Select mass matrix formulation
            if self.mass_type == 'consistent':
                Me = elem.classical_mass_matrix()
            elif self.mass_type == 'ahmadian':
                Me = elem.ahmadian_mass_matrix()
            else:
                raise ValueError(f"Unknown mass_type: {self.mass_type}")

            # Stiffness matrix (classical + exact centrifugal)
            Ke = elem.stiffness_matrix()

            # Select gyroscopic matrix formulation
            if self.gyro_type == 'classical':
                Ge = elem.classical_gyroscopic_matrix()
            elif self.gyro_type == 'optimal':
                Ge = elem.optimal_gyroscopic_matrix()
            elif self.gyro_type == 'inverse_method':
                Ge = elem.inverse_method_gyroscopic_matrix()
            else:
                raise ValueError(f"Unknown gyro_type: {self.gyro_type}")

            # Global DOF mapping for element
            gdofs = [3*e, 3*e+1, 3*e+2, 3*(e+1), 3*(e+1)+1, 3*(e+1)+2]

            # Assemble into global matrices
            for i in range(6):
                for j in range(6):
                    M[gdofs[i], gdofs[j]] += Me[i, j]
                    G[gdofs[i], gdofs[j]] += Ge[i, j]
                    K[gdofs[i], gdofs[j]] += Ke[i, j]

        return M, G, K

    def apply_boundary_conditions(self, M, G, K):
        """
        Apply cantilever boundary conditions: clamp root (node 0).
        Removes DOFs 0, 1, 2 (u, v, theta at root).

        Returns
        -------
        Mf, Gf, Kf : ndarray
            Reduced matrices with BC applied
        """
        fixed = [0, 1, 2]  # Clamped root
        free = [i for i in range(M.shape[0]) if i not in fixed]
        return (M[np.ix_(free, free)], 
                G[np.ix_(free, free)], 
                K[np.ix_(free, free)])

    def solve(self, n_modes=6):
        """
        Solve generalized eigenvalue problem for natural frequencies.

        State-space formulation for gyroscopic system.
        Extracts positive imaginary parts as physical frequencies.

        Parameters
        ----------
        n_modes : int
            Number of modes to return

        Returns
        -------
        omega : ndarray
            Sorted positive natural frequencies [rad/s]
        """
        M, G, K = self.assemble_global_matrices()
        M, G, K = self.apply_boundary_conditions(M, G, K)

        n = M.shape[0]
        Z = np.zeros((n, n))
        I = np.eye(n)

        # State matrix for first-order system
        A = np.block([[Z, I],
                      [-np.linalg.solve(M, K), -np.linalg.solve(M, G)]])

        # Compute eigenvalues
        vals = eig(A, right=False)

        # Extract positive imaginary parts (physical frequencies)
        pos_imag_vals = np.imag(vals)[np.imag(vals) > 1e-6]
        omega = np.sort(pos_imag_vals)

        return omega[:n_modes]

    def solve_full_eigenproblem(self, n_modes=6):
        """
        Solve full eigenvalue problem returning frequencies and mode shapes.

        Parameters
        ----------
        n_modes : int
            Number of modes to return

        Returns
        -------
        omega : ndarray
            Natural frequencies [rad/s]
        modes : ndarray
            Mode shape vectors (displacement components only, complex for gyroscopic)
        """
        M, G, K = self.assemble_global_matrices()
        M, G, K = self.apply_boundary_conditions(M, G, K)

        n = M.shape[0]
        Z = np.zeros((n, n))
        I = np.eye(n)

        A = np.block([[Z, I],
                      [-np.linalg.solve(M, K), -np.linalg.solve(M, G)]])

        vals, vecs = eig(A, right=True)

        # Extract positive frequencies and corresponding mode shapes
        pos_idx = np.imag(vals) > 1e-6
        omega = np.imag(vals[pos_idx])
        sort_idx = np.argsort(omega)
        omega = omega[sort_idx]

        # Mode shapes: extract displacement part (first n components)
        modes = vecs[:n, pos_idx][:, sort_idx]

        return omega[:n_modes], modes[:, :n_modes]

    def _extract_lateral_mode(self, mode_vec):
        """
        Extract lateral displacement v at each physical node from a reduced
        mode shape vector (after BC application).

        For gyroscopic systems, mode shapes are complex. Returns magnitude
        of lateral displacement for shape comparison.

        Parameters
        ----------
        mode_vec : ndarray, shape (n_free_dofs,)
            Reduced eigenvector (may be complex)

        Returns
        -------
        x : ndarray
            Node positions along blade [m]
        v : ndarray
            Lateral displacement magnitude at each node [m]
        """
        n_dof_reduced = len(mode_vec)
        n_nodes = (n_dof_reduced + 3) // 3
        x = np.linspace(0, self.L_total, n_nodes)
        v = np.zeros(n_nodes, dtype=complex)
        # Reduced DOFs: node 0 removed, so node i (1-indexed) maps to
        # DOFs [3*(i-1), 3*(i-1)+1, 3*(i-1)+2]; v is the middle one
        v[1:] = mode_vec[1::3]
        # Return magnitude for shape comparison (phase is arbitrary in eigenvectors)
        return x, np.abs(v)

    def solve_with_mac_tracking(self, n_modes=6, reference_modes=None):
        """
        Solve eigenproblem with MAC-based mode tracking.

        If reference_modes provided, tracks modes by shape similarity
        (Modal Assurance Criterion) rather than just frequency ordering.
        This is essential for tracking modes through parameter sweeps
        where mode ordering may swap.

        Mode shapes are interpolated to a common spatial grid so that
        meshes with different numbers of elements can be compared.

        Parameters
        ----------
        n_modes : int
            Number of modes to return
        reference_modes : ndarray, optional
            Reference mode shape vectors (n_dofs_reduced x n_modes)

        Returns
        -------
        omega : ndarray
            Tracked natural frequencies [rad/s]
        modes : ndarray
            Tracked mode shape vectors
        """
        omega_all, modes_all = self.solve_full_eigenproblem(n_modes=n_modes * 2)

        if reference_modes is None:
            return omega_all[:n_modes], modes_all[:, :n_modes]

        n_ref = reference_modes.shape[1]
        n_comp = len(omega_all)

        # Common interpolation grid for shape comparison
        target_x = np.linspace(0, self.L_total, 500)

        # Interpolate reference mode shapes to common grid and normalize
        ref_shapes = np.zeros((len(target_x), n_ref))
        for j in range(n_ref):
            x_ref, v_ref = self._extract_lateral_mode(reference_modes[:, j])
            ref_shapes[:, j] = np.interp(target_x, x_ref, v_ref)
            # Normalize
            norm = np.linalg.norm(ref_shapes[:, j])
            if norm > 1e-14:
                ref_shapes[:, j] /= norm

        # Interpolate computed mode shapes to common grid and normalize
        comp_shapes = np.zeros((len(target_x), n_comp))
        for i in range(n_comp):
            x_comp, v_comp = self._extract_lateral_mode(modes_all[:, i])
            comp_shapes[:, i] = np.interp(target_x, x_comp, v_comp)
            # Normalize
            norm = np.linalg.norm(comp_shapes[:, i])
            if norm > 1e-14:
                comp_shapes[:, i] /= norm

        # Compute MAC matrix between all computed modes and reference modes
        mac_matrix = np.zeros((n_comp, n_ref))
        for i in range(n_comp):
            for j in range(n_ref):
                mac_matrix[i, j] = compute_mac(comp_shapes[:, i], ref_shapes[:, j])

        # Greedy assignment: for each reference mode, find best matching computed mode
        assigned = []
        used = set()

        for j in range(n_ref):
            # Find best match among unused computed modes
            best_mac = -1
            best_i = -1
            for i in range(n_comp):
                if i not in used and mac_matrix[i, j] > best_mac:
                    best_mac = mac_matrix[i, j]
                    best_i = i

            if best_i >= 0:
                assigned.append((omega_all[best_i], modes_all[:, best_i], best_mac))
                used.add(best_i)

        # Preserve reference mode order (do NOT re-sort by frequency)
        omega = np.array([x[0] for x in assigned])
        modes = np.array([x[1] for x in assigned]).T
        macs = np.array([x[2] for x in assigned])

        # Warn if any MAC is poor (< 0.9)
        if np.any(macs < 0.9):
            print(f"  WARNING: Poor MAC tracking detected (min MAC = {np.min(macs):.3f})")

        return omega[:n_modes], modes[:, :n_modes]

    def verify_hamiltonian_structure(self):
        """
        Verify that the state matrix has Hamiltonian structure.

        For a conservative gyroscopic system:
        1. All eigenvalues should have Re(lambda) ≈ 0 (no damping/growth)
        2. Eigenvalues should come in symmetric pairs ±i*omega

        Returns
        -------
        dict with diagnostic information
        """
        M, G, K = self.assemble_global_matrices()
        M, G, K = self.apply_boundary_conditions(M, G, K)

        n = M.shape[0]
        Z = np.zeros((n, n))
        I = np.eye(n)

        A = np.block([[Z, I],
                      [-np.linalg.solve(M, K), -np.linalg.solve(M, G)]])

        vals = eig(A, right=False)

        real_parts = np.real(vals)
        imag_parts = np.imag(vals)

        # Check 1: Conservative system (no real parts)
        max_real = np.max(np.abs(real_parts))

        # Check 2: Eigenvalue pairing (symmetric about imaginary axis)
        pos_freqs = imag_parts[imag_parts > 1e-6]
        neg_freqs = -imag_parts[imag_parts < -1e-6]

        if len(pos_freqs) == len(neg_freqs) and len(pos_freqs) > 0:
            pairing_error = np.max(np.abs(np.sort(pos_freqs) - np.sort(neg_freqs)))
        else:
            pairing_error = np.inf

        return {
            'max_real_part': max_real,
            'is_conservative': max_real < 1e-10,
            'n_positive_modes': np.sum(imag_parts > 1e-6),
            'n_negative_modes': np.sum(imag_parts < -1e-6),
            'pairing_error': pairing_error,
            'is_properly_paired': pairing_error < 1e-10,
            'matrix_size': A.shape[0],
        }


# =============================================================================
# MODAL ASSURANCE CRITERION (MAC)
# =============================================================================
def compute_mac(phi1, phi2):
    """
    Modal Assurance Criterion between two mode shape vectors.

    MAC = |phi1^H * phi2|^2 / ((phi1^H * phi1) * (phi2^H * phi2))

    For real mode shapes, this reduces to the squared cosine of the
    angle between the vectors. MAC = 1 indicates identical shapes.

    Parameters
    ----------
    phi1, phi2 : ndarray
        Mode shape vectors (may be complex for gyroscopic systems)

    Returns
    -------
    mac : float
        Modal Assurance Criterion in [0, 1]
    """
    num = np.abs(np.vdot(phi1, phi2))**2
    den = np.real(np.vdot(phi1, phi1)) * np.real(np.vdot(phi2, phi2))
    if den < 1e-20:
        return 0.0
    return np.clip(num / den, 0.0, 1.0)


# =============================================================================
# ORTHOGONAL RAYLEIGH-RITZ BASELINE
# =============================================================================
class RayleighRitzRotatingBlade:
    """
    Rayleigh-Ritz method with orthogonal polynomial basis.

    Uses Gram-Schmidt orthogonalization on power series trial functions
    with the mass matrix as inner product. This eliminates the ill-conditioning
    that plagued the raw power series approach (condition number ~1e13).

    Suitable for non-rotating and low-speed rotating cases as an independent
    analytical-numerical cross-check.
    """

    def __init__(self, E, A, I, rho, Omega, L_total, n_terms=12):
        """
        Initialize orthogonal Rayleigh-Ritz model.

        Parameters
        ----------
        E, A, I, rho : float
            Material properties
        Omega : float
            Rotational speed [rad/s]
        L_total : float
            Blade length [m]
        n_terms : int
            Number of trial functions (default: 12, max recommended: 16)
        """
        if n_terms > 16:
            print(f"WARNING: n_terms={n_terms} may cause ill-conditioning. "
                  f"Recommended: n_terms <= 16.")

        self.E = E
        self.A = A
        self.I = I
        self.rho = rho
        self.Omega = Omega
        self.L_total = L_total
        self.EI = E * I
        self.rhoA = rho * A
        self.n_terms = n_terms

        # Build orthogonal basis
        self._build_orthogonal_basis()

    def _build_orthogonal_basis(self):
        """
        Build orthogonal polynomial basis via modified Gram-Schmidt.

        Raw functions: phi_i(x) = (x/L)^(i+2), i=0,...,n_terms-1
        Inner product: <f, g> = integral_0^L rhoA * f(x) * g(x) dx

        Stores basis as polynomial coefficients and quadrature values.
        """
        # High-order quadrature for accurate inner products
        xi_quad, w_quad = leggauss(50)
        x_pts = 0.5 * self.L_total * (xi_quad + 1)
        w_pts = 0.5 * self.L_total * w_quad

        n = self.n_terms
        raw_funcs = []

        # Raw power functions satisfying v(0)=v'(0)=0
        for i in range(n):
            phi = (x_pts / self.L_total) ** (i + 2)
            raw_funcs.append(phi)

        # Modified Gram-Schmidt orthogonalization
        self.basis_funcs = []
        self.basis_norms = []

        for i in range(n):
            p = raw_funcs[i].copy()

            # Orthogonalize against all previous basis functions
            for j, bj in enumerate(self.basis_funcs):
                ip = np.sum(w_pts * self.rhoA * p * bj)
                p = p - ip * bj  # bj already normalized

            # Normalize
            norm = np.sqrt(np.sum(w_pts * self.rhoA * p * p))
            if norm < 1e-14:
                raise RuntimeError(
                    f"Gram-Schmidt breakdown at term {i}. "
                    f"Basis functions are numerically dependent. "
                    f"Reduce n_terms (current: {n})."
                )

            p_norm = p / norm
            self.basis_funcs.append(p_norm)
            self.basis_norms.append(norm)

        # Store quadrature points for later evaluation
        self.x_quad = x_pts
        self.w_quad = w_pts

    def _shape(self, x, i):
        """Evaluate i-th orthogonal basis function at x using interpolation."""
        return np.interp(x, self.x_quad, self.basis_funcs[i])

    def _shape_deriv(self, x, i):
        """First derivative of i-th basis function (numerical differentiation)."""
        y = self.basis_funcs[i]
        dy = np.gradient(y, self.x_quad)
        return np.interp(x, self.x_quad, dy)

    def _shape_deriv2(self, x, i):
        """Second derivative of i-th basis function (numerical differentiation)."""
        y = self.basis_funcs[i]
        dy = np.gradient(y, self.x_quad)
        d2y = np.gradient(dy, self.x_quad)
        return np.interp(x, self.x_quad, d2y)

    def _tension(self, x):
        """Centrifugal tension field T(x)."""
        return 0.5 * self.rhoA * self.Omega**2 * (self.L_total**2 - x**2)

    def solve(self, n_modes=6):
        """
        Solve Rayleigh-Ritz eigenvalue problem.

        Returns
        -------
        omega : ndarray
            Natural frequencies [rad/s]
        """
        n = self.n_terms
        K = np.zeros((n, n))
        M = np.zeros((n, n))

        # Use stored quadrature points
        x_pts = self.x_quad
        w_pts = self.w_quad

        for i in range(n):
            for j in range(n):
                phi_i = self.basis_funcs[i]
                phi_j = self.basis_funcs[j]

                # Correct numerical differentiation using coordinate array
                dphi_i = np.gradient(phi_i, x_pts)
                dphi_j = np.gradient(phi_j, x_pts)
                d2phi_i = np.gradient(dphi_i, x_pts)
                d2phi_j = np.gradient(dphi_j, x_pts)

                T = self._tension(x_pts)

                # Strain energy: bending + tension stiffening
                K[i, j] = np.sum(w_pts * (self.EI * d2phi_i * d2phi_j + T * dphi_i * dphi_j))
                # Kinetic energy
                M[i, j] = np.sum(w_pts * self.rhoA * phi_i * phi_j)

        omega_sq = eig(K, M, right=False)
        omega = np.sqrt(np.real(omega_sq[np.real(omega_sq) > 0]))
        omega = np.sort(omega)
        return omega[:n_modes]


# =============================================================================
# CONVERGENCE ANALYSIS UTILITIES
# =============================================================================
def estimate_convergence_rate(ns, errors):
    """
    Fit error = C * h^p to estimate convergence order p.

    Parameters
    ----------
    ns : list of int
        Mesh sizes
    errors : list of float
        Errors corresponding to each mesh size

    Returns
    -------
    p : float
        Estimated convergence order
    C : float
        Estimated prefactor
    """
    hs = 1.0 / np.array(ns)
    log_h = np.log(hs)
    log_err = np.log(np.array(errors) + 1e-20)  # Guard against exact zeros
    # Linear regression in log-log space
    p, log_C = np.polyfit(log_h, log_err, 1)
    return p, np.exp(log_C)


# =============================================================================
# MAIN: COMPREHENSIVE COMPARISON STUDY
# =============================================================================
if __name__ == "__main__":
    print("=" * 120)
    print("RESEARCH-GRADE ROTATING BLADE FEM COMPARISON")
    print("Mass formulations: Consistent (Variational) | Ahmadian (Inverse Method)")
    print("Gyroscopic formulations: Classical (Galerkin) | Optimal (Tuned) | Inverse Method (PDE-Matched)")
    print("Reference: Exact analytical (non-rotating) + Per-formulation FEM-200 (rotating)")
    print("=" * 120)

    # =========================================================================
    # NON-ROTATING BENCHMARK: Exact Analytical vs FEM
    # =========================================================================
    print("\n" + "=" * 120)
    print("NON-ROTATING BENCHMARK: Exact Analytical Solution")
    print("=" * 120)

    exact_freqs = np.array([exact_cantilever_frequency(m, E, I, rho, A, L_total) 
                               for m in range(1, 7)])
    print(f"\nExact cantilever frequencies: {exact_freqs}")

    # Compare FEM against exact for multiple meshes
    print(f"\n{'Mesh':>6} | {'Mode 1':>12} | {'Err%':>8} | {'Mode 2':>12} | {'Err%':>8} | "
          f"{'Mode 3':>12} | {'Err%':>8}")
    print("-" * 90)

    for n in [4, 8, 16, 32, 64, 128]:
        fem = RotatingBladeFEM(E, A, I, rho, 0, L_total, n, 'consistent', 'classical')
        freqs = fem.solve(n_modes=3)

        e1 = abs(freqs[0] - exact_freqs[0]) / exact_freqs[0] * 100
        e2 = abs(freqs[1] - exact_freqs[1]) / exact_freqs[1] * 100
        e3 = abs(freqs[2] - exact_freqs[2]) / exact_freqs[2] * 100

        print(f"{n:6d} | {freqs[0]:12.4f} | {e1:8.4f} | {freqs[1]:12.4f} | {e2:8.4f} | "
              f"{freqs[2]:12.4f} | {e3:8.4f}")

    # Estimate convergence rate for Mode 1
    ns = [4, 8, 16, 32, 64, 128]
    errors_m1 = []
    for n in ns:
        fem = RotatingBladeFEM(E, A, I, rho, 0, L_total, n, 'consistent', 'classical')
        f = fem.solve(n_modes=1)[0]
        errors_m1.append(abs(f - exact_freqs[0]) / exact_freqs[0])

    p, C = estimate_convergence_rate(ns, errors_m1)
    print(f"\nConvergence rate for Mode 1: p = {p:.2f} (theory: p = 4 for EB beam eigenvalues)")

    # =========================================================================
    # RAYLEIGH-RITZ CROSS-CHECK (Orthogonal Basis)
    # =========================================================================
    print("\n" + "=" * 120)
    print("RAYLEIGH-RITZ CROSS-CHECK (Orthogonalized Basis)")
    print("=" * 120)

    for n_terms in [4, 6, 8, 10, 12]:
        try:
            rr = RayleighRitzRotatingBlade(E, A, I, rho, 0, L_total, n_terms=n_terms)
            rr_freq = rr.solve(n_modes=6)

            errs = []
            for i in range(min(6, len(rr_freq))):
                if i < len(exact_freqs):
                    errs.append(abs(rr_freq[i] - exact_freqs[i]) / exact_freqs[i] * 100)
                else:
                    errs.append(np.nan)

            print(f"n_terms={n_terms:2d}: {', '.join([f'{f:.2f} ({e:.4f}%)' for f, e in zip(rr_freq, errs)])}")
        except RuntimeError as e:
            print(f"n_terms={n_terms:2d}: FAILED - {e}")

    # =========================================================================
    # ROTATING CASE: Per-Formulation Reference Comparison
    # =========================================================================
    for Omega in [0, 50, 100, 200]:
        print("\n" + "=" * 120)
        print(f"ROTATION SPEED: Omega = {Omega} rad/s")
        print("=" * 120)

        # Define formulation combinations
        formulations = [
            ('consistent', 'classical', 'Cons+Cls'),
            ('consistent', 'optimal', 'Cons+Opt'),
            ('consistent', 'inverse_method', 'Cons+Inv'),
            ('ahmadian', 'classical', 'Ahm+Cls'),
            ('ahmadian', 'optimal', 'Ahm+Opt'),
            ('ahmadian', 'inverse_method', 'Ahm+Inv'),
        ]

        # Compute per-formulation converged reference (n=200)
        print("\nComputing per-formulation references (FEM-200)...")
        references = {}
        for mass, gyro, label in formulations:
            fem_ref = RotatingBladeFEM(E, A, I, rho, Omega, L_total, 200, mass, gyro)
            ref_freq = fem_ref.solve(n_modes=6)
            references[(mass, gyro)] = ref_freq
            print(f"  {label:10s}: Mode 1 = {ref_freq[0]:.6f} rad/s")

        # Hamiltonian verification for one formulation
        fem_check = RotatingBladeFEM(E, A, I, rho, Omega, L_total, 32, 'consistent', 'classical')
        ham = fem_check.verify_hamiltonian_structure()
        print(f"\nHamiltonian check (n=32, Cons+Cls):")
        print(f"  Conservative: {ham['is_conservative']} (max |Re| = {ham['max_real_part']:.2e})")
        print(f"  Properly paired: {ham['is_properly_paired']} (error = {ham['pairing_error']:.2e})")
        print(f"  Modes: +{ham['n_positive_modes']}/-{ham['n_negative_modes']} (expected: +{ham['matrix_size']//2}/-{ham['matrix_size']//2})")

        # Mesh convergence comparison
        print(f"\n{'Mesh':>6} | {'Cons+Cls':>12} | {'Cons+Opt':>12} | {'Cons+Inv':>12} | {'Ahm+Cls':>12} | {'Ahm+Opt':>12} | {'Ahm+Inv':>12}")
        print("-" * 90)

        for n in [4, 8, 16, 32, 64, 128]:
            freqs = {}
            for mass, gyro, label in formulations:
                fem = RotatingBladeFEM(E, A, I, rho, Omega, L_total, n, mass, gyro)
                freqs[label] = fem.solve(n_modes=1)[0]

            print(f"{n:6d} | {freqs['Cons+Cls']:12.4f} | {freqs['Cons+Opt']:12.4f} | {freqs['Cons+Inv']:12.4f} | "
                  f"{freqs['Ahm+Cls']:12.4f} | {freqs['Ahm+Opt']:12.4f} | {freqs['Ahm+Inv']:12.4f}")

        # Error analysis against per-formulation references
        print(f"\n{'Mesh':>6} | {'E_C+Cls%':>10} | {'E_C+Opt%':>10} | {'E_C+Inv%':>10} | {'E_A+Cls%':>10} | {'E_A+Opt%':>10} | {'E_A+Inv%':>10} | {'Best':>10}")
        print("-" * 95)

        for n in [4, 8, 16, 32, 64, 128]:
            errors = {}
            for mass, gyro, label in formulations:
                fem = RotatingBladeFEM(E, A, I, rho, Omega, L_total, n, mass, gyro)
                f = fem.solve(n_modes=1)[0]
                ref = references[(mass, gyro)][0]
                errors[label] = abs(f - ref) / ref * 100

            best_label = min(errors, key=errors.get)
            print(f"{n:6d} | {errors['Cons+Cls']:10.4f} | {errors['Cons+Opt']:10.4f} | {errors['Cons+Inv']:10.4f} | "
                  f"{errors['Ahm+Cls']:10.4f} | {errors['Ahm+Opt']:10.4f} | {errors['Ahm+Inv']:10.4f} | {best_label:>10}")

        # Convergence rate estimation
        print("\nConvergence rates (Mode 1, per formulation):")
        for mass, gyro, label in formulations:
            errs = []
            for n in [4, 8, 16, 32, 64]:
                fem = RotatingBladeFEM(E, A, I, rho, Omega, L_total, n, mass, gyro)
                f = fem.solve(n_modes=1)[0]
                ref = references[(mass, gyro)][0]
                errs.append(abs(f - ref) / ref)
            p, C = estimate_convergence_rate([4, 8, 16, 32, 64], errs)
            print(f"  {label:10s}: p = {p:.2f}")

    # =========================================================================
    # HIGHER MODES WITH MAC TRACKING
    # =========================================================================
    print("\n\n" + "=" * 120)
    print("HIGHER MODES WITH MAC TRACKING: Omega = 100 rad/s")
    print("=" * 120)

    Omega = 100

    # Reference modes from fine mesh
    fem_ref = RotatingBladeFEM(E, A, I, rho, Omega, L_total, 128, 'consistent', 'classical')
    ref_freq, ref_modes = fem_ref.solve_full_eigenproblem(n_modes=6)
    print(f"\nReference (n=128, Cons+Cls) frequencies: {ref_freq}")

    print(f"\n{'Mode':>6} | {'n=4 (MAC)':>14} | {'n=8 (MAC)':>14} | {'n=16 (MAC)':>14} | {'n=32 (MAC)':>14}")
    print("-" * 75)

    # Common grid for shape comparison across all meshes
    target_x = np.linspace(0, L_total, 500)

    for mode in range(6):
        print(f"{mode+1:4d} |", end="")
        for n in [4, 8, 16, 32]:
            fem = RotatingBladeFEM(E, A, I, rho, Omega, L_total, n, 'consistent', 'classical')
            freq, modes = fem.solve_with_mac_tracking(n_modes=6, reference_modes=ref_modes)

            # Interpolate both coarse and reference mode shapes to common grid for MAC
            x_coarse, v_coarse = fem._extract_lateral_mode(modes[:, mode])
            x_ref, v_ref = fem_ref._extract_lateral_mode(ref_modes[:, mode])
            v_coarse_i = np.interp(target_x, x_coarse, v_coarse)
            v_ref_i = np.interp(target_x, x_ref, v_ref)

            # Normalize before MAC
            vc_norm = np.linalg.norm(v_coarse_i)
            vr_norm = np.linalg.norm(v_ref_i)
            if vc_norm > 1e-14 and vr_norm > 1e-14:
                v_coarse_i = v_coarse_i / vc_norm
                v_ref_i = v_ref_i / vr_norm

            mac = compute_mac(v_coarse_i, v_ref_i)

            print(f" {freq[mode]:11.2f} ({mac:.3f}) |", end="")
        print()

    # =========================================================================
    # STRUCTURAL PROPERTY VERIFICATION
    # =========================================================================
    print("\n\n" + "=" * 120)
    print("STRUCTURAL PROPERTY VERIFICATION")
    print("=" * 120)

    elem = RotatingBladeElement(E, A, I, rho, 100, 0.25, 0.125, L_total)

    # Verify skew-symmetry of gyroscopic matrices
    G_cls = elem.classical_gyroscopic_matrix()
    G_opt = elem.optimal_gyroscopic_matrix()
    G_inv = elem.inverse_method_gyroscopic_matrix()

    print("\nGyroscopic matrix skew-symmetry check (should be ~0):")
    print(f"  Classical:    ||G + G^T||_F = {np.linalg.norm(G_cls + G_cls.T):.2e}")
    print(f"  Optimal:      ||G + G^T||_F = {np.linalg.norm(G_opt + G_opt.T):.2e}")
    print(f"  Inverse Method: ||G + G^T||_F = {np.linalg.norm(G_inv + G_inv.T):.2e}")

    # Verify symmetry of mass and stiffness matrices
    M_cls = elem.classical_mass_matrix()
    M_ahm = elem.ahmadian_mass_matrix()
    K = elem.stiffness_matrix()

    print("\nMass matrix symmetry check (should be ~0):")
    print(f"  Classical: ||M - M^T||_F = {np.linalg.norm(M_cls - M_cls.T):.2e}")
    print(f"  Ahmadian:  ||M - M^T||_F = {np.linalg.norm(M_ahm - M_ahm.T):.2e}")

    print("\nStiffness matrix symmetry check (should be ~0):")
    print(f"  ||K - K^T||_F = {np.linalg.norm(K - K.T):.2e}")

    # Verify positive definiteness of mass matrix
    print("\nMass matrix positive definiteness (min eigenvalue should be > 0):")
    print(f"  Classical: lambda_min = {np.min(np.linalg.eigvalsh(M_cls)):.6e}")
    print(f"  Ahmadian:  lambda_min = {np.min(np.linalg.eigvalsh(M_ahm)):.6e}")

    # Verify exact centrifugal stiffness vs old midpoint approximation
    Kg_exact = elem.centrifugal_stiffness_exact(n_quad=4)
    # Old approximate version for comparison
    T_avg = 0.5 * elem.rhoA * elem.Omega**2 * (elem.L_total**2 - elem.x_elem**2)
    scale = T_avg / elem.h
    Kg_approx = scale * np.array([
        [6/5,     elem.h/10,    -6/5,    elem.h/10],
        [elem.h/10,    2*elem.h**2/15,-elem.h/10,  -elem.h**2/30],
        [-6/5,   -elem.h/10,     6/5,   -elem.h/10],
        [elem.h/10,   -elem.h**2/30, -elem.h/10,   2*elem.h**2/15]
    ])

    diff = np.linalg.norm(Kg_exact - Kg_approx) / np.linalg.norm(Kg_exact)
    print(f"\nExact vs approximate Kg difference: {diff*100:.4f}%")