import os
import time
import torch
import numpy as np
import pandas as pd
import gymnasium as gym
import matplotlib.pyplot as plt
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
from environment import EnvPMSM

# Prevent CPU thread overhead on small MLPs (2x-3x faster on Windows)
torch.set_num_threads(1)

# PMSM System Parameters
SYS_PARAMS = {
    "dt": 1 / 10e3,             # Simulation step time [s]
    "r": 29.0808e-3,            # Phase Stator Resistance [Ohm]
    "ld": 0.91e-3,              # D-axis Inductance [H]
    "lq": 1.17e-3,              # Q-axis Inductance [H] (IPMSM: lq > ld)
    "lambda_PM": 0.172312604,   # Flux-linkage due to permanent magnets [Wb]
    "we": 50 * 2 * np.pi,       # Electrical speed [rad/s]
    "vdc": 1200,                # DC bus voltage [V]
    "sim_steps": 200,           # Simulation steps per episode (20 ms)
    "i_max": 200,               # Maximum current [A]
    "p": 3,                     # Number of pole pairs
    "alpha": 0.15,              # MTPA current penalty scaling factor
    "T_max": 160.0,             # Maximum torque [Nm]
    "id_ref": 0.0,              # Reference d-axis current [A]
    "iq_ref": 0.0,              # Reference q-axis current [A]
    "T_ref": 0.0,               # Reference torque [Nm]
}


class RandomResetWrapper(gym.Wrapper):
    """Randomizes initial currents and torque reference reproducibly before each reset."""
    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        env = self.unwrapped

        r = np.sqrt(env.np_random.uniform(0.0, 0.75 ** 2))
        theta = env.np_random.uniform(0.0, 2 * np.pi)
        env.id0 = float(r * np.cos(theta))
        env.iq0 = float(r * np.sin(theta))

        id_phys = env.i_max * env.id0
        iq_phys = env.i_max * env.iq0
        T_phys = 1.5 * env.p * (env.lambda_PM * iq_phys + (env.ld - env.lq) * id_phys * iq_phys)
        env.T0 = float(T_phys / env.T_max)
        env.T_ref = float(env.np_random.uniform(-0.65, 0.65) * env.T_max)

        return self.env.reset(options=options)


class EpisodeRewardLogger(BaseCallback):
    """Logs accumulated reward per episode and stops early if clearly levelled off."""
    def __init__(self, check_freq=50, plateau_window=50, plateau_tol=1.0, min_episodes=250, verbose=1):
        super().__init__(verbose)
        self.episode_rewards = []
        self.current_ep_reward = 0.0
        self.check_freq = check_freq
        self.plateau_window = plateau_window
        self.plateau_tol = plateau_tol
        self.min_episodes = min_episodes
        self.stopped_early_ep = None

    def _on_step(self) -> bool:
        self.current_ep_reward += float(self.locals["rewards"][0])
        if self.locals["dones"][0]:
            self.episode_rewards.append(self.current_ep_reward)
            ep_num = len(self.episode_rewards)
            self.current_ep_reward = 0.0

            if self.verbose and ep_num % self.check_freq == 0:
                avg_last_5 = np.mean(self.episode_rewards[-5:])
                print(f"Episode {ep_num:4d} | 5-Ep Moving Avg Reward: {avg_last_5:8.3f}")

            if ep_num >= self.min_episodes and ep_num >= 2 * self.plateau_window:
                prev_mean = np.mean(self.episode_rewards[-2 * self.plateau_window : -self.plateau_window])
                curr_mean = np.mean(self.episode_rewards[-self.plateau_window :])
                if abs(curr_mean - prev_mean) < self.plateau_tol:
                    self.stopped_early_ep = ep_num
                    print(
                        f"--> Early stopping at episode {ep_num}: reward plateaued at "
                        f"{curr_mean:.3f} (change {abs(curr_mean - prev_mean):.3f} < {self.plateau_tol})."
                    )
                    return False
        return True


def train_ddpg_agent(env, net_arch, save_path, total_episodes=500, seed=42):
    """Trains a DDPG agent with identical Actor and Critic hidden layer dimensions."""
    n_actions = env.action_space.shape[-1]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))
    policy_kwargs = dict(net_arch=net_arch)

    model = DDPG(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        action_noise=action_noise,
        learning_rate=1e-3,
        buffer_size=50_000,
        batch_size=64,
        train_freq=(1, "episode"),
        gradient_steps=50,
        tau=0.005,
        gamma=0.99,
        learning_starts=1000,
        device="cpu",
        seed=seed,
        verbose=0,
    )

    logger = EpisodeRewardLogger(check_freq=50)
    total_timesteps = total_episodes * env.unwrapped.max_steps

    start_time = time.perf_counter()
    model.learn(total_timesteps=total_timesteps, callback=logger)
    train_time_s = time.perf_counter() - start_time

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    return model, np.array(logger.episode_rewards), train_time_s, logger.stopped_early_ep


def plot_moving_average(rewards_dict, window=5, save_fig="images/ddpg_training_curves.png"):
    """Plots the 5-episode moving average of accumulated reward per episode."""
    plt.figure(figsize=(10, 5))
    for label, rewards in rewards_dict.items():
        if len(rewards) >= window:
            ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
            episodes = np.arange(window, len(rewards) + 1)
            plt.plot(episodes, ma, linewidth=1.8, label=f"{label} (5-ep MA)")
    plt.xlabel("Episode")
    plt.ylabel("Accumulated Reward (5-Episode Moving Average)")
    plt.title("DDPG Training Performance (5-Episode Moving Average)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_fig), exist_ok=True)
    plt.savefig(save_fig, dpi=300)
    plt.show()


def generate_test_cases(n_cases=10, seed=123):
    """Generates 10 reproducible normalized starting states and torque references."""
    rng = np.random.default_rng(seed)
    test_cases = []
    for _ in range(n_cases):
        r = np.sqrt(rng.uniform(0.0, 0.75 ** 2))
        theta = rng.uniform(0.0, 2 * np.pi)
        id0_norm = float(r * np.cos(theta))
        iq0_norm = float(r * np.sin(theta))
        te_ref_norm = float(rng.uniform(-0.65, 0.65))
        test_cases.append({"id0": id0_norm, "iq0": iq0_norm, "Te_ref_norm": te_ref_norm})
    return test_cases


def evaluate_agent(model, env, test_cases):
    """Evaluates a trained agent on the 10 test cases using 4 quantitative metrics."""
    rmse_list, sse_list, settling_list, current_mag_list = [], [], [], []
    sample_trajectories = []

    raw_env = env.unwrapped
    for idx, case in enumerate(test_cases):
        raw_env.id0 = case["id0"]
        raw_env.iq0 = case["iq0"]
        id_phys = raw_env.i_max * raw_env.id0
        iq_phys = raw_env.i_max * raw_env.iq0
        T_phys = 1.5 * raw_env.p * (
            raw_env.lambda_PM * iq_phys + (raw_env.ld - raw_env.lq) * id_phys * iq_phys
        )
        raw_env.T0 = float(T_phys / raw_env.T_max)
        raw_env.T_ref = case["Te_ref_norm"] * raw_env.T_max

        obs, _ = raw_env.reset()
        te_hist = [obs[2]]
        te_ref_hist = [obs[3]]
        id_hist = [obs[0]]
        iq_hist = [obs[1]]
        idq_mag_hist = [np.sqrt(obs[0] ** 2 + obs[1] ** 2)]

        for _ in range(raw_env.max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = raw_env.step(action)

            te_hist.append(obs[2])
            te_ref_hist.append(obs[3])
            id_hist.append(obs[0])
            iq_hist.append(obs[1])
            idq_mag_hist.append(np.sqrt(obs[0] ** 2 + obs[1] ** 2))

            if terminated or truncated:
                break

        te_hist = np.array(te_hist)
        te_ref_hist = np.array(te_ref_hist)
        idq_mag_hist = np.array(idq_mag_hist)

        rmse = float(np.sqrt(np.mean((te_hist - te_ref_hist) ** 2)))
        ss_start = int(0.8 * len(te_hist))
        sse = float(np.mean(np.abs(te_hist[ss_start:] - te_ref_hist[ss_start:])))

        errors = np.abs(te_hist - te_ref_hist)
        unsettled = np.where(errors > 0.05)[0]
        settling_steps = int(unsettled[-1] + 1) if len(unsettled) > 0 else 0

        ss_current_mag = float(np.mean(idq_mag_hist[ss_start:]))

        rmse_list.append(rmse)
        sse_list.append(sse)
        settling_list.append(settling_steps)
        current_mag_list.append(ss_current_mag)

        if idx < 2:
            sample_trajectories.append({
                "case": case,
                "te": te_hist,
                "te_ref": te_ref_hist,
                "id": np.array(id_hist),
                "iq": np.array(iq_hist),
            })

    summary = {
        "Torque RMSE (norm)": f"{np.mean(rmse_list):.4f} ± {np.std(rmse_list):.4f}",
        "Steady-State Error (norm)": f"{np.mean(sse_list):.4f} ± {np.std(sse_list):.4f}",
        "Settling Time (steps)": f"{np.mean(settling_list):.1f} ± {np.std(settling_list):.1f}",
        "SS Current Mag (norm)": f"{np.mean(current_mag_list):.4f} ± {np.std(current_mag_list):.4f}",
    }
    return summary, sample_trajectories


def plot_qualitative_trajectories(traj_deep, traj_shallow, save_fig="images/ddpg_step_comparison.png"):
    """Plots normalized torque and dq-currents for qualitative comparison (Part 3e)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, (t1, t2) in enumerate(zip(traj_deep, traj_shallow)):
        steps = np.arange(len(t1["te"]))
        axes[0, col].plot(steps, t1["te_ref"], "k--", label="Te_ref (norm)")
        axes[0, col].plot(steps, t1["te"], label="Te [256, 128, 64]")
        axes[0, col].plot(steps, t2["te"], label="Te [128]")
        axes[0, col].set_title(f"Test Case {col + 1}: Te_ref = {t1['case']['Te_ref_norm']:.2f}")
        axes[0, col].set_ylabel("Normalized Torque")
        axes[0, col].grid(True, alpha=0.3)
        axes[0, col].legend()

        axes[1, col].plot(steps, t1["id"], label="id [256, 128, 64]")
        axes[1, col].plot(steps, t1["iq"], label="iq [256, 128, 64]")
        axes[1, col].plot(steps, t2["id"], "--", label="id [128]")
        axes[1, col].plot(steps, t2["iq"], "--", label="iq [128]")
        axes[1, col].set_xlabel("Simulation Step")
        axes[1, col].set_ylabel("Normalized Current")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_fig), exist_ok=True)
    plt.savefig(save_fig, dpi=300)
    plt.show()


if __name__ == "__main__":
    test_cases = generate_test_cases(n_cases=10, seed=123)
    print("Generated 10 normalized test cases (id0, iq0, Te_ref_norm):")
    for i, tc in enumerate(test_cases, 1):
        print(f"  Case {i:2d}: id0={tc['id0']:+.3f}, iq0={tc['iq0']:+.3f}, Te_ref={tc['Te_ref_norm']:+.3f}")

    # --- PART 3(a): DDPG with [256, 128, 64] ---
    print("\n=== Training Part 3(a): DDPG [256, 128, 64] ===")
    env_3a = RandomResetWrapper(EnvPMSM(SYS_PARAMS, meas_noise=False))
    model_3a, rewards_3a, time_3a, stop_3a = train_ddpg_agent(
        env_3a, net_arch=[256, 128, 64], save_path="weights/ddpg_256_128_64", total_episodes=500, seed=42
    )
    print(f"Finished 3(a) in {time_3a:.1f}s (Episodes run: {len(rewards_3a)})")

    # --- PART 3(c): DDPG with [128] ---
    print("\n=== Training Part 3(c): DDPG [128] ===")
    env_3c = RandomResetWrapper(EnvPMSM(SYS_PARAMS, meas_noise=False))
    model_3c, rewards_3c, time_3c, stop_3c = train_ddpg_agent(
        env_3c, net_arch=[128], save_path="weights/ddpg_128", total_episodes=500, seed=42
    )
    print(f"Finished 3(c) in {time_3c:.1f}s (Episodes run: {len(rewards_3c)})")

    plot_moving_average({
        "DDPG [256, 128, 64] (Part 3a)": rewards_3a,
        "DDPG [128] (Part 3c)": rewards_3c,
    })

    # --- PARTS 3(b) & 3(d): Evaluate on the 10 random normalized points ---
    eval_env = EnvPMSM(SYS_PARAMS, meas_noise=False)
    metrics_3b, traj_3b = evaluate_agent(model_3a, eval_env, test_cases)
    metrics_3d, traj_3d = evaluate_agent(model_3c, eval_env, test_cases)

    # --- PART 3(e): Quantitative & Qualitative Comparison ---
    comparison_df = pd.DataFrame({
        "DDPG [256, 128, 64] (3b)": {**metrics_3b, "Training Time (s)": f"{time_3a:.1f}"},
        "DDPG [128] (3d)": {**metrics_3d, "Training Time (s)": f"{time_3c:.1f}"},
    })
    print("\n=== Part 3(e) Quantitative Comparison (Mean ± Std across 10 Test Cases) ===")
    print(comparison_df.to_string())

    plot_qualitative_trajectories(traj_3b, traj_3d)
