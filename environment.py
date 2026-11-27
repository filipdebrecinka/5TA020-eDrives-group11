from gymnasium import spaces
import gymnasium as gym
import numpy as np
import scipy.signal as signal


class EnvPMSM(gym.Env):
    def __init__(self, sys_params, meas_noise=False, render_mode=None, alpha=0.15):
        # System parameters
        self.dt = sys_params["dt"]                  # Simulation step time [s]
        self.r = sys_params["r"]                    # Phase Stator Resistance [Ohm]
        self.ld = sys_params["ld"]                  # D-axis Inductance [H]
        self.lq = sys_params["lq"]                  # Q-axis Inductance [H]
        self.lambda_PM = sys_params["lambda_PM"]    # Flux-linkage due to PM [Wb]
        self.we = sys_params["we"]                  # Nominal electrical speed [rad/s]
        self.vdc = sys_params["vdc"]                # DC bus voltage [V]
        self.p = sys_params.get("p", 3)             # Pole pairs (default 3 if not in dict)

        # Maximum simulation steps per episode
        self.max_steps = sys_params["sim_steps"]

        # Maximum voltage [V] and current [A]
        self.vdq_max = self.vdc / 2
        self.i_max = sys_params["i_max"]

        # Maximum achievable torque for normalization (at q-axis limit)
        self.te_max = 1.5 * self.p * (
            self.lambda_PM * self.i_max + abs(self.ld - self.lq) * (self.i_max ** 2)
        )

        # MTPA reward weight (0 < alpha < 1)
        self.alpha = alpha

        # Default references and initial values
        self.id_ref = sys_params.get("id_ref", 0.0)
        self.iq_ref = sys_params.get("iq_ref", 0.0)
        self.te_ref = 0.0
        self.id0 = 0.0
        self.iq0 = 0.0
        self.randomize_reset = True

        # Measurement noise
        self.meas_noise = meas_noise

        # Define discrete state-space representation
        self.__state_space()

        # Action space: normalized [vd, vq] in [-1, 1]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Extended Observation space: [id_norm, iq_norm, Te_norm, Te_ref_norm]
        self.observation_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.render_mode = render_mode

    def compute_torque(self, id_val, iq_val):
        """Electromagnetic torque equation for PMSM."""
        return 1.5 * self.p * (
            self.lambda_PM * iq_val + (self.ld - self.lq) * id_val * iq_val
        )

    def step(self, action: np.ndarray):
        # Measurement noise
        SNR = 40  # [dB]
        noise_gain = 1 / np.power(10, SNR / 20)
        e = np.random.normal(0, noise_gain) if self.meas_noise else 0.0

        # Denormalize action
        action_vdq = self.vdq_max * np.clip(action, -1.0, 1.0)

        s_t = np.array([self.id, self.iq])
        id_next, iq_next = self.ad @ s_t + self.bd @ action_vdq + self.wd

        # Limit current magnitude within i_max circle
        norm_idq_next = np.sqrt(id_next ** 2 + iq_next ** 2)
        if norm_idq_next > self.i_max:
            factor = self.i_max / norm_idq_next
            id_next *= factor
            iq_next *= factor

        # Compute torque at next step
        te_next = self.compute_torque(id_next, iq_next)

        # Normalize states and torque
        id_next_norm = np.clip(id_next / self.i_max + e, -1.0, 1.0)
        iq_next_norm = np.clip(iq_next / self.i_max + e, -1.0, 1.0)
        te_next_norm = np.clip(te_next / self.te_max, -1.0, 1.0)
        te_ref_norm = np.clip(self.te_ref / self.te_max, -1.0, 1.0)

        obs = np.array(
            [id_next_norm, iq_next_norm, te_next_norm, te_ref_norm],
            dtype=np.float32,
        )

        # Reward function: R(k) = R_tracking + alpha * R_MTPA
        # R_tracking in [-1, 0], R_MTPA in [-1, 0]
        r_tracking = -np.abs(te_next_norm - te_ref_norm)
        i_mag_norm = np.sqrt((id_next / self.i_max) ** 2 + (iq_next / self.i_max) ** 2)
        r_mtpa = -i_mag_norm
        reward = float(r_tracking + self.alpha * r_mtpa)

        # Update states
        self.id = id_next
        self.iq = iq_next
        self.steps += 1
        terminated = bool(self.steps >= self.max_steps)

        info = {
            "Te": te_next,
            "Te_ref": self.te_ref,
            "Te_norm": te_next_norm,
            "Te_ref_norm": te_ref_norm,
            "i_mag_norm": i_mag_norm,
        }

        return obs, reward, terminated, False, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        if options is not None:
            # Deterministic reset for the 10 benchmark test points (Parts 3b & 3d)
            id0_norm = float(options.get("id0", 0.0))
            iq0_norm = float(options.get("iq0", 0.0))
            te_ref_norm = float(options.get("Te_ref_norm", 0.5))
        elif self.randomize_reset:
            # Random normalized initial currents inside unit circle & random torque ref
            r = np.sqrt(self.np_random.uniform(0.0, 0.8 ** 2))
            theta = self.np_random.uniform(0.0, 2 * np.pi)
            id0_norm = r * np.cos(theta)
            iq0_norm = r * np.sin(theta)
            te_ref_norm = self.np_random.uniform(-0.7, 0.7)
        else:
            id0_norm = self.id0
            iq0_norm = self.iq0
            te_ref_norm = self.te_ref / self.te_max

        self.id = self.i_max * id0_norm
        self.iq = self.i_max * iq0_norm
        self.te_ref = self.te_max * te_ref_norm

        te_init = self.compute_torque(self.id, self.iq)
        te_init_norm = np.clip(te_init / self.te_max, -1.0, 1.0)

        obs = np.array(
            [id0_norm, iq0_norm, te_init_norm, te_ref_norm],
            dtype=np.float32,
        )
        return obs, {}

    def __state_space(self):
        a = np.array([
            [-self.r / self.ld, self.we * self.lq / self.ld],
            [-self.we * self.ld / self.lq, -self.r / self.lq],
        ])
        b = np.array([[1 / self.ld, 0], [0, 1 / self.lq]])
        w = np.array([[0], [-self.we * self.lambda_PM / self.lq]])
        c = np.eye(2)
        d = np.zeros((2, 2))

        bw = np.hstack((b, w))
        dw = np.hstack((d, np.zeros((2, 1))))
        (ad, bdw, cd, _, _) = signal.cont2discrete((a, bw, c, dw), self.dt, method="zoh")

        self.ad = ad
        self.bd = bdw[:, : b.shape[1]]
        self.wd = bdw[:, b.shape[1] :].squeeze()
        self.cd = cd