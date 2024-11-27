import gymnasium as gym
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import VecNormalize
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from rps_game import RPSEnv
from sb3_contrib.common.maskable.evaluation import evaluate_policy


SIZE = 4
N_PIECES = 6


def train():
    def make_env():
        env = RPSEnv(size=SIZE, n_pieces=N_PIECES)
        env = ActionMasker(env, lambda env: env.compute_action_mask())
        env = gym.wrappers.TimeLimit(env, max_episode_steps=100)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    
    vec_env = VecNormalize(
        make_vec_env(make_env, n_envs=128),
        norm_obs=True,
        norm_reward=True
    )

    # Create and train the model
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        ent_coef=0.01,
        learning_rate=0.001
    )
    model.learn(total_timesteps=10_000_000)

    # Save the model
    model.save("maskable_ppo_rps")

    # import matplotlib.pyplot as plt
    # results = model.ep_info_buffer  # Episode rewards and lengths
    # rewards = [info['r'] for info in results]
    # plt.plot(rewards)
    # plt.xlabel('Episode')
    # plt.ylabel('Reward')
    # plt.show()


def eval():
    # Load the trained model
    model = MaskablePPO.load("maskable_ppo_rps") # TODO: MAX NUMBER OF STEPS PER EPISODE??

    # Watch the agent in action
    env = RPSEnv(render_mode="human", size=SIZE, n_pieces=N_PIECES)
    obs, _ = env.reset()
    reward_sum = 0
    for _ in range(100):  # Run for 100 timesteps
        action_mask = env.compute_action_mask()
        action, _ = model.predict(obs, action_masks=action_mask)
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        print(reward_sum)
        env.render()


if __name__ == "__main__":
    # train()
    eval()
