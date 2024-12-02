import os
from sb3_contrib import MaskablePPO

from rps_game.env import RPSEnv


SIZE = 4
TOTAL_TIMESTEPS = 100


def eval(model):
    env = RPSEnv(render_mode="human", size=SIZE, n_holes=2)
    # Watch the agent in action
    obs, _ = env.reset()
    for _ in range(TOTAL_TIMESTEPS):
        # Compute the action mask
        action_mask = env.compute_action_mask()
        action, _ = model.predict(obs, action_masks=action_mask)
        print(action)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            env.reset()
        env.render()


if __name__ == "__main__":
    # Load the trained model
    model_dir = "./models/"
    model = MaskablePPO.load(os.path.join(model_dir, "maskable_ppo_rps"))
    eval(model)
