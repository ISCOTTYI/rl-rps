import os
import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from rps_game.opponent import RandomOpponent, ModelOpponent
from rps_game.env import RPSEnv


# Game constants
SIZE = 4
N_HOLES = 2

# Training constants
MAX_EPISODE_LENGTH = 100
TOTAL_TIMESTEPS = int(5e6)
LEARNING_RATE = 0.0003

# Self-play constants
MODEL_SAVE_DIR = "./models/self-play-train/"
MODEL_NAME = "self_play_train"
EVAL_FREQ = 5_000  # In units of n_envs in VecEnv; 1 = n_envs timesteps => 320.000 timesteps


class SelfPlayWrapper(gym.Wrapper):
    def __init__(self, env: RPSEnv, best_model_save_path: str):
        super().__init__(env)
        self.load_path = os.path.join(best_model_save_path, "best_model.zip")
        self.t_last_model_update = -1
    
    def reset(self, **kwargs):
        model_available = os.path.exists(self.load_path)
        # More random if there is no model
        if not model_available:
            self.env.opponent = RandomOpponent()
            return self.env.reset(**kwargs)
        
        t_model_update = os.path.getmtime(self.load_path)
        # New version of the model available
        if self.t_last_model_update < t_model_update:
            self.t_last_model_update = t_model_update
            model = MaskablePPO.load(self.load_path)
            opp = ModelOpponent(model)
            self.env.opponent = opp
        return self.env.reset(**kwargs)


def make_env():
    env = RPSEnv(size=SIZE, n_holes=N_HOLES, opponent=RandomOpponent())
    env = ActionMasker(env, lambda env: env.compute_action_mask())
    env = gym.wrappers.TimeLimit(env, max_episode_steps=MAX_EPISODE_LENGTH)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = SelfPlayWrapper(env, MODEL_SAVE_DIR)
    return env


def train():
    vec_env = make_vec_env(make_env, n_envs=64)

    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        ent_coef=0.0,
        learning_rate=LEARNING_RATE
    )

    save_best_model_callback = MaskableEvalCallback(
        vec_env,
        eval_freq=EVAL_FREQ,
        best_model_save_path=MODEL_SAVE_DIR,
        verbose=True
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True,
                callback=save_best_model_callback)
    return model

if __name__ == "__main__":
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    model = train()
    model.save(os.path.join(MODEL_SAVE_DIR, MODEL_NAME))
