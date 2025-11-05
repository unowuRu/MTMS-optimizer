import numpy as np
import multiprocessing as mp
import torch
import torch.optim as optim
from typing import Optional, Sequence, Tuple, List, Dict, Any
from scipy.constants import physical_constants, hbar
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize, root, Bounds, NonlinearConstraint
from scipy.linalg import eigh, null_space



def _theta_row_worker(args: Tuple) -> np.ndarray:
    """
    Worker function to compute a single row of the theta_m matrix for a given mode.
    This function is defined at the top level to be pickle-able for multiprocessing.
    """
    # 인자 언패킹
    mode_idx, row_idx, eta, tlist, n_e, sins, coss, inner_sin, inner_cos = args
    

   # fi 계산 (row_idx에 해당하는 함수)
    if 1 <= row_idx + 1 <= 2 * n_e:
        fi = sins[row_idx]
    else:
        fi = coss[row_idx - 2 * n_e]
    
    # 단일 행 계산
    theta_m_row = np.zeros((4 * n_e, len(tlist)), dtype=float)
    for j in range(4 * n_e):
        if 1 <= j + 1 <= 2 * n_e:
            inner = inner_sin[j]
        else:
            inner = inner_cos[j - 2 * n_e]
            
        integrand = fi * inner
        theta_m_row[j, :] = -2.0 * (eta ** 2) * cumulative_trapezoid(integrand, tlist, initial=0.0)
        
    return mode_idx, row_idx, theta_m_row

class MTMS:
    """
    Multitone Mølmer-Sørensen (MTMS) gate optimization class.

    MTMS class calculates the frequencies and parameters required to implement
    a multitone Mølmer-Sørensen gate for a trapped-ion system.
    """
    


    def __init__(
            self,
            mass_number: int = 138,
            trap_freq_in_MHz: float = 1.0, # in MHz
            wavelength_raman_in_nm: float = 622, # in nm
            time_step: int = 1000,
            gate_tau: float = 1.0, # in micro-second
            num_ions: int = 2,
            num_modes: int = 2,
            mode_freqs: Optional[Sequence[float]] = None, # in Mrad/s
            etas: Optional[Sequence[float]] = None,
            num_tones: int = 4,
            rabifreq: float = 1.0,
            parallel: bool = True,
            gate_type: str = "type1",
        ) -> None:
        """
        Initialize all parameters and precompute internal variables and matrices for MTMS optimization.
        
        Args:
            mass_number : int, optional
                Mass number of target ion (default is 138 Barium)
            trap_freq_in_MHz : float, optional
                Axial trap frequency in MHz unit (default is 1 MHz)
            wavelength_raman_in_nm : float, optional
                Wavelength of raman beam in nm unit (default is 622 nm)
            time_step : int, optional
                Number of time steps for the gate duration (default is 100).
            gate_tau : float, optional
                Duration of the gate in microseconds (defalut is 1.0).
            num_ions : int, optional
                Number of ions in the system (default is 2).
            num_modes : int, optional
                Number of motional modes (default is 2).
            mode_freqs : list, optional
                Frequencies of the motional modes (in Mrad/s).
            etas : list, optional
                Lamb-Dicke parameters for each mode.
            num_tones : int, optional
                Number of tones in the multitone gate (from +w1 to +wn)
            rabifreq : float, optional
                Rabi frequency for the gate (default is 1.0).
            gate_type : str, optional
                Type of gate, can be "type1", "type2", or "type3" (default is "type1").

        The constructor sets up all system parameters, computes time lists,
        initializes frequency combs for the tones, and precomputes all matrices
        needed for null-space based constrained optimization of the MTMS gate.
        """

        # Save scalar and array parameters as attributes
        self.mass_number: int = mass_number
        self.mass: float = mass_number * physical_constants['atomic mass constant'][0]
        self.trap_freq: float = 2.0 * np.pi * trap_freq_in_MHz # in Mrad/s
        self.wavelength_raman: float = wavelength_raman_in_nm * 1e-9
        self.time_step: int = time_step
        self.gate_tau: float = gate_tau
        self.num_ions: int = num_ions
        self.num_modes: int = num_modes

        # Compute normal mode eigenvectors and eigenvalues for the system (bij, mu)
        # sqrt(mu) * trap freq = mode freq
        self.bij, self.mu = self.compute_bij(self.num_ions)

        # Motional mode frequencies (shape: [num_modes])
        if mode_freqs is None:
            self.mode_freqs: np.ndarray = np.sqrt(self.mu) * self.trap_freq
        else:
            self.mode_freqs: np.ndarray = np.asarray(mode_freqs[:num_modes], dtype=float)

        # Lamb-Dicke parameters (shape: [num_modes])
        if etas is None:
            self.etas: np.ndarray = 2 * (2 * np.pi / self.wavelength_raman) * np.sqrt(hbar / (2.0 * self.mass * self.mode_freqs * 1e6))
        else:
            self.etas: np.ndarray = np.asarray(etas[:num_modes], dtype=float)

        # Time grid (shape: [time_step])
        self.tlist: np.ndarray = np.linspace(0.0, self.gate_tau, self.time_step)

        self.rabifreq: float = rabifreq
        self.gate_type: str = gate_type.lower()
        
        # Generate frequency comb for tones (±n), skipping zero
        # The frequencies are set as multiples of the fundamental frequency, which is determined by the gate duration.
        # The fundamental frequency is given by w_n = 2*pi*n/gate_tau, where n is an integer that ranges from -num_tones to num_tones, excluding zero.
        # Result: [w₁, w₂, ..., wₙ, -w₁, -w₂, ..., -wₙ]
        self.tones_freqs: np.ndarray = 2 * np.pi * np.concatenate((np.arange(1, num_tones + 1, 1), np.arange(-1, -num_tones - 1, -1))) / self.gate_tau
        self.num_tones: int = num_tones # n_e

        # --- Precompute matrices required for gate optimization ---
        
        # Precompute displacement and second-order effects coefficient matrices needed for constraints
        self.compute_a_vector()
        self.compute_b_vector()

        # Construct the constraint matrix for the given gate type
        self.compute_L_matrix()

        # Find a basis for the null space of the constraint matrix L
        self.compute_nullspace_basis_K()

        # Precompute the time-dependent entangling-phase vector for the tones
        self.compute_theta_vector(parallel=parallel)

        # Compute A_m matrices for each motional mode
        self.compute_A_m()

    def set_gate_tau(self, tau: float, time_step: int) -> None:
        self.gate_tau = tau
        self.time_step = time_step
        self.tlist = np.linspace(0.0, self.gate_tau, self.time_step)

    def set_num_ions(self, num_ions: int) -> None:
        self.num_ions = num_ions
        self.compute_bij(self.num_ions)

    def set_num_modes(self, num_modes: int) -> None:
        self.num_modes = num_modes

    def set_mode_freqs(self, mode_freqs: Sequence[float]) -> None:
        if len(mode_freqs) != self.num_modes:
            raise ValueError(
                f"Expected n = {self.num_modes} mode frequencies, got {len(mode_freqs)}"
            )
        self.mode_freqs = np.array(mode_freqs)

    def set_etas(self, etas: Sequence[float]) -> None:
        if len(etas) != self.num_modes:
            raise ValueError(
                f"Expected n = {self.num_modes} eta values, got {len(etas)}"
            )
        self.etas = np.array(etas)

    def set_gate_type(self, gate_type: str) -> None:
        valid = ["type1", "type2", "type3"]
        gate = gate_type.lower()
        if gate not in valid:
            raise ValueError(f"Invalid gate type. Choose from {valid}.")
        self.gate_type = gate

    def set_num_tones(self, num_tones: int) -> None:
        if num_tones < 1:
            raise ValueError("Number of tones must be at least 1")
        self.tones_freqs: np.ndarray = 2 * np.pi * np.concatenate((np.arange(1, num_tones + 1, 1), np.arange(-1, -num_tones - 1, -1))) / self.gate_tau
        self.num_tones = num_tones

    def get_tlist(self) -> np.ndarray:
        return self.tlist

    def get_mode_freqs(self) -> np.ndarray:
        return self.mode_freqs

    def get_tone_freqs(self) -> np.ndarray:
        return self.tones_freqs
    
    def f_car(self, c_n, s_n):
        return self.rabifreq * sum(
            c * np.cos(w * self.tlist) - s * np.sin(w * self.tlist)
            for c, s, w in zip(c_n, s_n, self.tones_freqs)
        )

    def f_sdf(self, c_n, s_n):
        return self.rabifreq * sum(
            c * np.sin(w * self.tlist) + s * np.cos(w * self.tlist)
            for c, s, w in zip(c_n, s_n, self.tones_freqs)
        )

    def compute_bij(self, num_ions: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the bij coefficients for the specified ion and mode.

        Args:
        ----
            num_ions : int
                Total number of ions in the system.
        
        Attributes:
        ----------
            self.bij : np.ndarray (shape: [num_modes, num_ions])
                The bij coefficients for i-th mode to j-th ion.
            self.mu : np.ndarray (shape: [num_modes, ])
                The eigenvalues corresponding to each mode.
                The square root of the eigenvalues gives the mode frequencies.

        References:
        ----------
            James, D.
            Quantum dynamics of cold trapped ions with application to quantum computation.
            Appl Phys B 66, 181-190 (1998).
            https://doi.org/10.1007/s003400050373
            https://arxiv.org/abs/quant-ph/9702053
        """
        
        def equations(u: np.ndarray) -> np.ndarray:
            """
            Return the residuals r_m(u) of the N coupled algebraic equations that define
            the dimensionless equilibrium positions of an ion chain in a 1D harmonic trap
            (James 1998, Eq. (5)).

            Model:
                V = Σ_m (1/2) M ω_z^2 x_m^2  +  Σ_{m≠n} (Z^2 e^2) / (8π ε0 |x_n - x_m|)

            Nondimensionalization:
                l^3 = Z^2 e^2 / (4π ε0 M ω_z^2),   u_m = x_m^(0) / l   (Z=1 for singly charged ions)

            Equilibrium condition (∂V/∂x_m = 0) in dimensionless form:
                r_m(u) = u_m
                        - Σ_{n=1}^{m-1} 1/(u_m - u_n)^2
                        + Σ_{n=m+1}^{N} 1/(u_m - u_n)^2  = 0,    m=1..N

            This function evaluates r(u) for a given vector u (length N). To find the
            equilibrium positions, use a root finder (e.g. scipy.optimize.root) so that
            r(u*) ≈ 0, then recover physical positions via x_m = l · u_m.

            Notes:
            - Provide a strictly increasing initial guess (u_1 < … < u_N) to avoid division by zero.
            - This implementation assumes Z = 1 (singly ionized species).
            """
            eqs = []
            for m in range(num_ions):
                um = u[m]
                sum1 = sum(1.0 / (um - u[n])**2 for n in range(m))
                sum2 = sum(1.0 / (um - u[n])**2 for n in range(m + 1, num_ions))
                eqs.append(um - sum1 + sum2)
            return np.array(eqs)

        # Initial guess: symmetric positions
        u_guess = np.linspace(-num_ions / 2, num_ions / 2, num_ions)
        sol = root(equations, u_guess)
        if not sol.success:
            raise RuntimeError("Root finding did not converge.")
        
        u = sol.x

        # Build A matrix
        A = np.zeros((num_ions, num_ions))
        for m in range(num_ions):
            for n in range(num_ions):
                if m == n:
                    A[m, n] = 1 + 2 * sum(
                        1.0 / abs(u[m] - u[p])**3 for p in range(num_ions) if p != m
                    )
                else:
                    A[m, n] = -2 / abs(u[m] - u[n])**3

        # Find eigenvalues (mu) and eigenvectors (bij) of A
        mu, bij = eigh(A)

        # Adjust signs: for each eigenvector, ensure the sum >= 0
        for p in range(num_ions):
            if np.sum(bij[:, p]) < 0:
                bij[:, p] *= -1
        
        print("Computing bij done.")
        return bij.T, mu

    def compute_a_vector(self) -> None:
        """
        Precompute the a_m vector for all motional modes.

        Attributes:
        ----------
            self.a_vector : numpy.ndarray (shape : (num_modes, 4 * n_e, len(tlist)))
                A 3D array where n_e is the number of positive tones.
                Each entry a_vector[m, j, t] corresponds to the integral for the j-th tone at time t for mode m.
                The first n_e entries correspond to the positive tones and the last n_e entries correspond to the negative tones.
        """
        n_e = self.num_tones
        tlist  = self.tlist
        a_vector = np.zeros((self.num_modes, 4 * n_e, len(tlist)), dtype=complex)
        
        for mode_idx in range(self.num_modes):
            nu_m = self.mode_freqs[mode_idx]
            integrand = np.zeros((len(tlist),), dtype=complex)
            for j in range(1, 4 * n_e + 1):
                if 1 <= j <= 2 * n_e:
                    omega_j = self.tones_freqs[j - 1]
                    integrand = np.sin(omega_j * tlist) * np.exp(1j * nu_m * tlist)
                elif 2 * n_e + 1 <= j <= 4 * n_e:
                    omega_j = self.tones_freqs[j - 2 * n_e - 1]
                    integrand = np.cos(omega_j * tlist) * np.exp(1j * nu_m * tlist)

                a_vector[mode_idx, j - 1, :] = cumulative_trapezoid(integrand, tlist, initial = 0)

        self.a_vector = a_vector

        print("Compuging a vector done.")

    def compute_b_vector(self) -> None:
        """
        Precompute the b_vector for all motional modes.

        Attributes:
        ----------
            self.b_vector : numpy.ndarray (shape : (num_modes, 2 * num_modes, 4 * n_e, len(tlist)))

        m1 and m2 are the indices of the motional modes.
        (m1, m2, :, :)
        b_m1,m2(t)  = ∫ ∑ Ω{c_n * cos(w_n * t) - s_n * sin(w_n * t)} * exp(i * (nu_m1 + nu_m2) * t) dt
        (m1, num_modes + m2, :, :)
        b_m1,-m2(t) = ∫ ∑ Ω{c_n * cos(w_n * t) - s_n * sin(w_n * t)} * exp(i * (nu_m1 - nu_m2) * t) dt
        """
        n_e = self.num_tones
        tlist  = self.tlist
        b_vector = np.zeros((self.num_modes, 2 * self.num_modes, 4 * n_e, len(tlist)), dtype=complex)
        
        integrand_plus = np.zeros((len(tlist),), dtype=complex)
        integrand_minus = np.zeros((len(tlist),), dtype=complex)

        for mode_idx1 in range(self.num_modes):
            nu_m1 = self.mode_freqs[mode_idx1]
            for mode_idx2 in range(self.num_modes):
                nu_m2 = self.mode_freqs[mode_idx2]
                for j in range(1, 4 * n_e + 1):
                    if 1 <= j <= 2 * n_e:
                        omega_j = self.tones_freqs[j - 1]
                        integrand_plus = np.sin(omega_j * tlist) * np.exp(1j * (nu_m1 + nu_m2) * tlist)
                        integrand_minus = np.sin(omega_j * tlist) * np.exp(1j * (nu_m1 - nu_m2) * tlist)
                    elif 2 * n_e + 1 <= j <= 4 * n_e:
                        omega_j = self.tones_freqs[j - 2 * n_e - 1]
                        integrand_plus = np.cos(omega_j * tlist) * np.exp(1j * (nu_m1 + nu_m2) * tlist)
                        integrand_minus = np.cos(omega_j * tlist) * np.exp(1j * (nu_m1 - nu_m2) * tlist)

                    b_vector[mode_idx1, mode_idx2, j - 1, :] = cumulative_trapezoid(integrand_plus, tlist, initial = 0)
                    b_vector[mode_idx1, mode_idx2 + self.num_modes, j - 1, :] = cumulative_trapezoid(integrand_minus, tlist, initial = 0)

        self.b_vector = b_vector
        print("Compuging b vector done.")

    @staticmethod
    def _theta_for_mode(args):
        # i = args[0]
        # ts = time.perf_counter()
        # pid = os.getpid()
        # tid = threading.get_ident()
        # pname = current_process().name  # 'MainProcess'면 다프로세스 아님
        # print(f"[{ts:.6f}] i={i:.3f} PID={pid} TID={tid} PROC={pname}", flush=True)
        # print(f"Worker {args[0]} running in PID {os.getpid()}")
        nu_m, eta, tlist, dt, n_e, tones_freqs = args
        nu_t = np.sin(nu_m * tlist)

        # 사전 계산
        sins = [np.sin(w * tlist) for w in tones_freqs]
        coss = [np.cos(w * tlist) for w in tones_freqs]
        inner_sin = [dt * np.convolve(sins[j], nu_t, mode='full')[:len(tlist)] for j in range(len(tones_freqs))]
        inner_cos = [dt * np.convolve(coss[j], nu_t, mode='full')[:len(tlist)] for j in range(len(tones_freqs))]

        theta_m = np.zeros((4 * n_e, 4 * n_e, len(tlist)), dtype=float)

        for i in range(1, 4 * n_e + 1):
            if 1 <= i <= 2 * n_e:
                fi = sins[i - 1]
            else:
                fi = coss[i - 2 * n_e - 1]

            for j in range(1, 4 * n_e + 1):
                if 1 <= j <= 2 * n_e:
                    inner = inner_sin[j - 1]
                else:
                    inner = inner_cos[j - 2 * n_e - 1]

                integrand = fi * inner
                theta_m[i - 1, j - 1, :] = -2.0 * (eta ** 2) * cumulative_trapezoid(integrand, tlist, initial=0.0)

        return theta_m
    
    def compute_theta_vector(self, parallel: bool = True) -> None:
        """
        Compute theta_vector for all motional modes.

        Parameters
        ----------
        parallel : bool, default=True
            If True, use multiprocessing.Pool.map to compute each mode in parallel.
            If False, compute sequentially in the current process.
        """
        ''' 기존 함수
        n_e = self.num_tones
        tlist = self.tlist
        dt = tlist[1] - tlist[0]
        num_modes = self.num_modes
        tones_freqs = self.tones_freqs

        args_list = [
            (self.mode_freqs[mode_idx], self.etas[mode_idx], tlist, dt, n_e, tones_freqs)
            for mode_idx in range(num_modes)
        ]

        if parallel:
            ctx = mp.get_context("spawn")   # 안전한 cross-platform context
            with ctx.Pool(processes=min(mp.cpu_count(), num_modes)) as pool:
                results = pool.map(MTMS._theta_for_mode, args_list)
        else:
            results = [MTMS._theta_for_mode(args) for args in args_list]

        self.theta_vector = np.stack(results, axis=0)

        '''

        #Compute theta_vector for all motional modes with enhanced parallelism.
        
        #This version breaks down the calculation into smaller tasks (one row of theta_m
        #per task) to fully utilize all available CPU cores, especially when the number
        #of modes is smaller than the number of cores.

        n_e = self.num_tones
        tlist = self.tlist
        dt = tlist[1] - tlist[0]
        num_modes = self.num_modes
        tones_freqs = self.tones_freqs

        # 각 (mode, row) 조합에 대한 작업 목록 생성
        # 총 num_modes * (4 * n_e) 개의 작업이 생성됨
        tasks = []
        for mode_idx in range(num_modes):
            nu_m = self.mode_freqs[mode_idx]
            eta = self.etas[mode_idx]

            sins = [np.sin(w * tlist) for w in tones_freqs]
            coss = [np.cos(w * tlist) for w in tones_freqs]
            nu_t = np.sin(nu_m * tlist)
            
            inner_sin = [dt * np.convolve(sins[j], nu_t, mode='full')[:len(tlist)] for j in range(len(tones_freqs))]
            inner_cos = [dt * np.convolve(coss[j], nu_t, mode='full')[:len(tlist)] for j in range(len(tones_freqs))]

        # 해당 모드의 row 작업들을 tasks에 추가
            for row_idx in range(4 * n_e):
                args = (
                    mode_idx, row_idx, eta, tlist, n_e,
                    sins, coss, inner_sin, inner_cos
                )
                tasks.append(args)

        if parallel:
            with mp.Pool(processes=mp.cpu_count()) as pool:
                results = pool.map(_theta_row_worker, tasks)
        else:
            results = [_theta_row_worker(args) for args in tasks]

        theta_vector_final = np.zeros((num_modes, 4 * n_e, 4 * n_e, len(tlist)), dtype=float)
        for mode_idx_res, row_idx_res, theta_m_row in results:
            theta_vector_final[mode_idx_res, row_idx_res, :, :] = theta_m_row
        
        self.theta_vector = theta_vector_final
        print("Computing theta vector done.")
        
    def compute_L_matrix(self) -> None:
        """
        Precompute the coefficient matrix with given constraints such as zero-displacement and 2nd order effects. (equation 13, 14).
        The structure and size of the matrix depend on the gate type.
            - "type1" and "type2" gates have a matrix of shape (num_modes, 4 * n_e). (13)
            - "type3" gates have a matrix of shape (num_modes + num_modes * num_modes, 4 * n_e). (14)

        Attributes:
        ----------
            self.L_matrix : np.ndarray (shape: (num_modes, 4 * n_e) or (num_modes + num_modes * num_modes, 4 * n_e))
                Type of gate, can be "type1", "type2", or "type3".
                - "type1" and "type2" gates have a matrix of shape (num_modes, 4 * n_e).
                - These gates consider the constraint of equation (7), (8) and (10) in the paper.
                - "type3" gate have a matrix of shape (num_modes + num_modes * num_modes, 4 * n_e).
                - Type3 gate further include the second order constraint of equation (9) in the paper.

        Raises:
        ------
            ValueError: If the gate type is not one of "type1", "type2", or "type3".

        """
        gate_type = self.gate_type.lower()
        a_vector = self.a_vector[:, :, -1]  # shape (num_modes, 4 * n_e)
        if gate_type in ("type1", "type2"):
            # self.L_matrix = a_vector
            self.L_matrix = np.concatenate([np.real(a_vector), np.imag(a_vector)], axis=0)
            print("Shape L : ", self.L_matrix.shape)
            print("Rank L : ", np.linalg.matrix_rank(self.L_matrix))
        elif gate_type == "type3":
            b_vector = self.b_vector[:, :, :, -1]  # shape (num_modes, 2 * num_modes, 4 * n_e)
            self.L_matrix = np.concatenate((a_vector, b_vector.reshape(b_vector.shape[0] * b_vector.shape[1], -1)), axis=0)
        else:
            raise ValueError("Invalid gate type. Choose from 'type1', 'type2', or 'type3'.")
        
    def compute_nullspace_basis_K(self) -> None:
        """
        Get the basis vectors for Ker(L) such that Omega = K x solves L Omega = 0.

        Returns
        -------
        K : np.ndarray
            Null space matrix of shape (4 * n_e, l) where l is the dimension of Ker(L)
        """
        self.basis_kernel_K = null_space(self.L_matrix)  # Store the null space basis
        print("Shape Ker(L) : ", self.basis_kernel_K.shape)
        print("Rank Ker(L) : ", np.linalg.matrix_rank(self.basis_kernel_K))
        if self.basis_kernel_K.shape[1] == 0:
            raise ValueError("The null space of L is empty. Please check the L matrix.")
    
    def compute_A_m(self) -> None:
        """
        Precompute a basis for the null space of the constraint matrix L.
        For each mode m, constructs:
        A_m = K.T · [0.5·(theta + theta.T)] · K -> (m, l, 4 * n_e) @ (m, 4 * n_e, 4 * n_e, len(tlist)) @ (m, 4 * n_e, l) -> (m, l, l, len(tlist))

        Attributes:
        ----------
            self.A_m_matrix : np.ndarray (shape: (num_modes, l, l, len(tlist)))
                A_m matrices for each motional mode m, where l is the dimension of Ker(L).
                Each A_m is a matrix of shape (l, l, len(tlist)).
        """
        theta = self.theta_vector           # shape: (num_modes, 4 * n_e, 4 * n_e, len(tlist))
        K = self.basis_kernel_K             # shape: (4 * n_e, l)
        theta_tilde = 0.5 * (theta + np.swapaxes(theta, 1, 2))

        self.A_m_matrix = np.einsum('pj,mjit,iq->mpqt', K.T, theta_tilde, K)
    
    def get_theta_m(self, x: np.ndarray, final: bool = False) -> np.ndarray:
        """
        Compute the entangling phase Θ_m for each motional mode m.

        Args:
        ----
            x : np.ndarray
                Real vector of shape (l,)

        Returns:
        --------
            theta_m : np.ndarray (shape: (num_modes, len(tlist)))
                A vector of entangling phases Θ_m for each motional mode m.
                - if final is False: shape (num_modes, len(tlist))  # Θ_m(t) for all t
                - if final is True : shape (num_modes,)             # Θ_m(T) at final time
        """
        A_m = self.A_m_matrix # shape: (num_modes, l, l, len(tlist))

        if final:
            A_m_final = A_m[:, :, :, -1]    # shape: (num_modes, l, l) at final time
            theta_m_final = np.einsum('j,mji,i->m', x.T, A_m_final, x)
            return theta_m_final
        
        theta_m = np.einsum('j,mjit,i->mt', x.T, A_m, x)
        return theta_m

    def get_theta_ij(self, x: np.ndarray, i: int, j: int, final: bool = False) -> np.ndarray:
        """
        Compute the entangling phase Θ_{ij} for ion pair (i,j).
        Θ_{ij} = ∑_m b_{i,m} * b_{j,m} * Θ_m, where Θ_m = xᵀ A_m x.


        Args:
        ----
            x : np.ndarray
                Real vector of shape (l,) representing the optimization variable.
            i : int
                Index of the first ion in the pair (0 <= i < num_ions).
            j : int
                Index of the second ion in the pair (i < j < num_ions).

        Returns:
        -------
            theta_ij : np.ndarray (shape: (len(tlist),))
                A vector of entangling phases Θ_{ij} for the ion pair (i,j) at each time step.
                - if final is False: np.ndarray of shape (len(tlist),)
                - if final is True : float  (scalar at final time)
        """
        
        if final:
            theta_m_final = self.get_theta_m(x, final=final)      # Θ_m at final time
            theta_ij_final = np.einsum('m,m->', self.bij[:, i] * self.bij[:, j], theta_m_final)
            return theta_ij_final

        theta_m = self.get_theta_m(x, final=final)              # Θ_m at all times
        theta_ij = np.einsum('m,mt->t', self.bij[:, i] * self.bij[:, j], theta_m)
        
        return theta_ij

    def set_entangling_phase(
        self,
        target_phases: Optional[Dict[Tuple[int, int], float]] = None,
        default_phase: float = 0.0
    ) -> None:
        """
        Register entangling phase constraints for ion pairs.

        This method stores the desired final entangling phases Θ_{ij}(T), in radians,
        for selected ion pairs. Any pair not explicitly provided will be assigned
        `default_phase`. Indices are 0-based and must satisfy 0 <= i < j < num_ions.
        
        Args:
        ----
            target_phases : dict, optional
                Optional mapping from an ion pair (i, j) to its target
                entangling phase at the final gate time T.
                Example:
                `{(0, 1): np.pi/4, (1, 2): 0.3*np.pi}`.
            default_phase : float, optional
                Phase (in radians) to use for any (i, j) pair that is not
                present in `target_phases`.
        """
        self.phase_constraints = target_phases or {}
        self.default_phase = default_phase
    
    def optimize_slsqp(
        self,
        *,
        x0: Optional[np.ndarray] = None,
        bounds: Optional[Sequence[Tuple[float, float]]] = None,
        use_jac: bool = True,                 # Use analytic gradient for the objective
        ftol: Optional[float] = None,         # Forwarded as SLSQP 'ftol' if not None 
        eps: Optional[float] = None,          # Forwarded as SLSQP 'eps' if not None 
        maxiter: int = 200,
        disp: bool = True,
        slsqp_options: Optional[Dict[str, Any]] = None,  # 
    ) -> tuple:
        """
        Minimize ||K x||² subject to Θ_{ij}(T) = target_phase for all ion pairs (i < j),
        using the SLSQP algorithm.

        The decision variable is x ∈ |R^l, where K ∈ |R^{(4n_e) * l} is a basis of Ker(L).
        The objective is convex (quadratic), but the equality constraints are nonconvex
        (quadratic in x), so SLSQP finds a local feasible stationary point.

        Args:
        ----
            x0 : np.ndarray, optional
                Initial guess for the optimization variable x. If None, a random vector is used.
                shape must be (l,), where l = dim(Ker(L)).
            bounds : sequence of (float, float) pairs
                Bounds for each element of x. If None, no bounds are applied.
                shape must be (l, 2), where l = dim(Ker(L)).
            use_jac : bool, optional
                If True, use the analytic gradient of the objective function. Default is True.
            ftol : float, optional
                Tolerance for termination by the change in the objective function value.
                If None, the default value of SLSQP is used.
            eps : float, optional
                Step size for numerical approximation of the Jacobian if `use_jac` is False.
                If None, the default value of SLSQP is used.
            maxiter : int, optional
                Maximum number of iterations for the optimizer. Default is 200.
            disp : bool, optional
                If True, display convergence messages. Default is True.
            slsqp_options : dict, optional
                Additional options to pass to the SLSQP optimizer.

        Returns:
        -------
            result : OptimizeResult
                The optimization result represented as a `OptimizeResult` object.
                Important attributes include:
                - `x`: The solution array (optimized x).
                - `fun`: The value of the objective function at the solution.
                - `success`: A boolean flag indicating if the optimizer exited successfully.
                - `message`: A string message providing more details about the exit status.
            cost_history : list of float
                History of the objective function values at each iteration.

        Notes:
        -----
            - The objective function is ||K x||², with gradient ∇=2 Kᵀ K x.
            - Equality constraints enforce Θ_{ij}(T) = target_phase for all ion pairs (i < j).
            - Pairs are generated as all i < j over `self.num_ions`.
            - Targets come from `self.phase_constraints` with fallback to `self.default_phase`.
        """
        
        K: np.ndarray = self.basis_kernel_K      # Shape: (4*n_e, l)
        num_of_kernel = K.shape[1]
        if x0 is None:
            x0 = np.random.randn(num_of_kernel)
        else:
            x0 = np.asarray(x0, dtype=float)
            if x0.shape != (num_of_kernel,):
                raise ValueError(f"x0 shape must be ({num_of_kernel},), got {x0.shape}")

        G = K.T @ K                               # Shape: (l, l)

        # Objective: f(x) = ||Kx||²
        def cost(x: np.ndarray) -> float:
            z = K @ x
            return float(z @ z)

        # Analytic gradient of the objective: ∇f(x) = 2 Kᵀ K x
        def cost_grad(x: np.ndarray) -> np.ndarray:
            return 2.0 * (G @ x)

        # Progress callback
        self.cost_history = []
        def _callback(xk: np.ndarray):
            val = cost(xk)
            self.cost_history.append(val)
            if disp:
                print(f"iter={len(self.cost_history):03d}, cost={val:.3e}", flush=True)


        # Build equality constraints: Θ_{ij}(T) = target_phase for all i < j
        constraints: List[Dict[str, Any]] = []
        phase_constraints = getattr(self, "phase_constraints", None) or {}
        default_phase = getattr(self, "default_phase", 0.0)
        pairs = [(i, j) for i in range(self.num_ions) for j in range(i + 1, self.num_ions)]

        for (ti, tj) in pairs:
            target_phase = phase_constraints.get((ti, tj), default_phase)
            def _gen_constraint(ii: int, jj: int, phase: float):
                # SLSQP will finite-difference this constraint by default
                return lambda x: float(self.get_theta_ij(x, ii, jj, final=True) - phase)

            constraints.append({'type': 'eq', 'fun': _gen_constraint(ti, tj, target_phase)})

        # Build SLSQP options
        opts: Dict[str, Any] = {'maxiter': maxiter, 'disp': disp}
        if ftol is not None:
            opts['ftol'] = float(ftol)
        if eps is not None:
            opts['eps'] = float(eps)
        if slsqp_options:
            opts.update(slsqp_options)

        jac_param = cost_grad if use_jac else None

        # Run SLSQP
        res = minimize(
            cost,
            x0,
            method='SLSQP',
            jac=jac_param,
            bounds=bounds,
            constraints=constraints,
            callback=_callback,
            options=opts
        )
        return res, self.cost_history
    
# ... class MTMS ...

    # MTMS 클래스 내부에 새로운 메소드로 추가
    def optimize_adam(
        self,
        *,
        x0: Optional[np.ndarray] = None,
        maxiter: int = 10000,
        lr: float = 0.01,
        penalty_strength: float = 1.0, # 이 값은 현재 사용되지 않지만, 나중을 위해 남겨둡니다.
        objective: str = 'constraint'
        ) -> tuple:
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        # --- PyTorch Tensor로 변환 ---
        K = torch.from_numpy(self.basis_kernel_K).float().to(device)
        G = K.T @ K
        
        if x0 is None:
            l = K.shape[1]
            x = torch.randn(l, requires_grad=True, device=device)
        else:
            x = torch.from_numpy(x0).float().requires_grad_(True).to(device)

        pairs = [(i, j) for i in range(self.num_ions) for j in range(i + 1, self.num_ions)]
        phase_constraints = getattr(self, "phase_constraints", None) or {}
        default_phase = getattr(self, "default_phase", 0.0)
        targets = torch.tensor([phase_constraints.get(p, default_phase) for p in pairs], dtype=torch.float, device=device)
        
        A_m_final = torch.from_numpy(self.A_m_matrix[:, :, :, -1]).float().to(device)
        bij_T = torch.from_numpy(self.bij).float().to(device)

        # --- 옵티마이저 정의 ---
        optimizer = optim.Adam([x], lr=lr)
        cost_history = []
        
        print("\n--- Starting Adam Optimization ---")
        # --- 학습 루프 (하나의 for 루프만 있어야 합니다) ---
        print(f"\n--- Starting Adam Optimization (Objective: {objective}) ---")
        for epoch in range(maxiter):
            optimizer.zero_grad()

            # 1. 원래 비용 함수 (출력 및 기록용)
            original_cost = x.T @ G @ x
            
            # 2. 제약 조건 위반 정도 계산 (누락된 부분 추가)
            theta_m = torch.einsum('j,mji,i->m', x, A_m_final, x)
            bij_prod = torch.stack([bij_T[:, i] * bij_T[:, j] for i, j in pairs])
            final_thetas = torch.einsum('km,m->k', bij_prod, theta_m)
            
            constraint_violation = torch.sum((final_thetas - targets)**2)

            # 3. 최종 손실 함수 (목표 위상에만 집중)
            loss = constraint_violation

            # 4. 그래디언트 계산
            loss.backward()
            
            # (선택) 그래디언트 유효성 검사
            if x.grad is None or not torch.isfinite(x.grad).all():
                print(f"!!! Epoch {epoch+1}: Invalid gradient detected! Stopping optimization. !!!")
                break
            
            # 5. 파라미터 업데이트
            optimizer.step()
            
            # 기록 및 출력
            cost_history.append(original_cost.item())
            if (epoch + 1) % 500 == 0:
                print(f"Epoch [{epoch+1}/{maxiter}], Loss (Constraint Violation): {loss.item():.4e}, Cost: {original_cost.item():.4e}")

        # --- 최종 결과 반환 ---
        final_x = x.detach().cpu().numpy()
        final_cost = cost_history[-1] if cost_history else float('inf')
        result = {'x': final_x, 'fun': final_cost, 'success': True, 'nit': maxiter}
        
        return result, cost_history



           
        