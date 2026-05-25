import os
import gymnasium as gym
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env

from rps_game.env import RPSEnv
from rps_game.opponent import PassiveOpponent


SIZE = 4
N_HOLES=2
MAX_EPISODE_LENGTH = 100
LEARNING_RATE = 0.0003
TOTAL_TIMESTEPS = int(5e6)
MODEL_NAME = "maskable_ppo_rps"


def make_venv(n_envs=64):
    def construct_env():
        op = PassiveOpponent()
        env = RPSEnv(size=SIZE, n_holes=N_HOLES, opponent=op)
        env = ActionMasker(env, lambda env: env.compute_action_mask())
        env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_EPISODE_LENGTH)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    return make_vec_env(construct_env, n_envs=n_envs)


def train():
    vec_env = make_venv(n_envs=64)
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        ent_coef=0.001,
        # gamma=0.999,
        learning_rate=LEARNING_RATE,
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True)
    return model


if __name__ == "__main__":
    model = train()
    model_dir = "./models/"
    model.save(os.path.join(model_dir, MODEL_NAME))
