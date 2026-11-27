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
        self.alpha  = sys_params["alpha"]           # Adding alpha to scale R_MTPA
        self.max_steps = sys_params["sim_steps"]

        # Maximum current [A] and Torque [Nm]
        self.i_max  = sys_params["i_max"]
        self.T_max  = sys_params["T_max"]

        # Reference values
        self.id_ref = sys_params["id_ref"]
        self.iq_ref = sys_params["iq_ref"]
        self.T_ref  = sys_params["T_ref"]
        # Maximum achievable torque for normalization (at q-axis limit)
        self.te_max = 1.5 * self.p * (
            self.lambda_PM * self.i_max + abs(self.ld - self.lq) * (self.i_max ** 2)
        )

        # Initial values
        self.id0 = 0
        self.iq0 = 0
        self.T0 = 0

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

        # Observations
        self.min_id,     self.max_id     = [-1.0, 1.0]
        self.min_iq,     self.max_iq     = [-1.0, 1.0]
        self.min_T,      self.max_T      = [-1.0, 1.0]
        self.min_T_ref,  self.max_T_ref  = [-1.0, 1.0]

        self.low_observations = np.array(
            [self.min_id, self.min_iq, self.min_T, self.min_T_ref], dtype=np.float32
        )
        self.high_observations = np.array(
            [self.max_id, self.max_iq, self.max_T, self.max_T_ref], dtype=np.float32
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

        # s(t+1) = ad * s(t) + bd * a(t) + w
        id_next, iq_next = self.ad @ s_t + self.bd @ a_t + self.wd
        # Rescale the current states to limit it within the boundaries if needed
        norm_idq_next = np.sqrt(np.power(id_next, 2) + np.power(iq_next, 2))
        factor_idq = self.i_max / norm_idq_next
        factor_idq = factor_idq if factor_idq < 1 else 1
        id_next, iq_next = factor_idq * np.array([id_next, iq_next])

        # Normalize observation
        id_next_norm = id_next / self.i_max
        iq_next_norm = iq_next / self.i_max
        # Observation: [id, iq]
        obs = np.array([id_next_norm + e, iq_next_norm + e], dtype=np.float32)

        # Normalize states and torque
        id_next_norm = np.clip(id_next / self.i_max + e, -1.0, 1.0)
        iq_next_norm = np.clip(iq_next / self.i_max + e, -1.0, 1.0)
        te_next_norm = np.clip(te_next / self.te_max, -1.0, 1.0)
        te_ref_norm = np.clip(self.te_ref / self.te_max, -1.0, 1.0)

        # Reward function
        id_norm = (self.id + e) / self.i_max
        iq_norm = (self.iq + e)/ self.i_max
        id_ref_norm = self.id_ref / self.i_max
        iq_ref_norm = self.iq_ref / self.i_max
        e_id = np.abs(id_norm - id_ref_norm)
        e_iq = np.abs(iq_norm - iq_ref_norm)

        reward = -(e_id + e_iq)

        # Update states
        self.id = id_next
        self.iq = iq_next
        
        # Increase simulations steps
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

        # Initialization of normalized dq-currents
        # [id,iq]
        id_norm = self.id0
        iq_norm = self.iq0

        # Store idq
        self.id = self.i_max * id_norm
        self.iq = self.i_max * iq_norm

        obs = np.array([id_norm, iq_norm], dtype=np.float32)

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