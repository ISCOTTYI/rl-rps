import os
import numpy as np
from sb3_contrib import MaskablePPO

from rps_game.env import RPSEnv
from rps_game.opponent import BaseOpponent, RandomOpponent, PassiveOpponent


SIZE = 4
TOTAL_TIMESTEPS = 100


def eval(model, opponentCls):
    env = RPSEnv(render_mode="human", size=SIZE, n_holes=2,
                 opponentCls=opponentCls)
    # Watch the agent in action
    obs, _ = env.reset()
    for _ in range(TOTAL_TIMESTEPS):
        # Compute the action mask
        action_mask = env.compute_action_mask()
        action, _ = model.predict(obs, action_masks=action_mask)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            env.reset()
        env.render()


def self_play(model):

    def switch_sides(obs: np.ndarray):
        copy = obs.copy()
        obs[(copy == 1) | (copy == 2) | (copy == 3)] += 3
        obs[(copy == 4) | (copy == 5) | (copy == 6)] -= 3
        return obs
    
    env = RPSEnv(render_mode="human", size=SIZE, n_holes=2,
                 opponentCls=BaseOpponent)
    obs, _ = env.reset()
    for _ in range(TOTAL_TIMESTEPS):
        # Compute the action mask
        action_mask = env.compute_action_mask()
        if env.game.next_player == 1:
            obs = switch_sides(obs)
        action, _ = model.predict(obs, action_masks=action_mask)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            env.reset()
        env.render()


if __name__ == "__main__":
    # Load the trained model
    model_dir = "./models/"
    model = MaskablePPO.load(os.path.join(model_dir, "maskable_ppo_rps"))
    eval(model, PassiveOpponent)
    # self_play(model)
