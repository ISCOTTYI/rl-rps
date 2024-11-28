import gymnasium as gym
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from rps_game.envs.single_piece_env import RPSEnv
from sb3_contrib.common.maskable.evaluation import evaluate_policy


SIZE = 3


def train():
    def make_env():
        env = RPSEnv(size=SIZE)
        env = ActionMasker(env, lambda env: env.compute_action_mask())
        env = gym.wrappers.TimeLimit(env, max_episode_steps=100)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        return env
    
    vec_env = VecNormalize(
        make_vec_env(make_env, n_envs=64),
        norm_obs=True,
        norm_reward=True
    )

    # Create and train the model
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        ent_coef=0.001,
        learning_rate=0.0003
    )
    model.learn(total_timesteps=3_000_000)

    # Save the model
    model.save("maskable_ppo_single_piece_rps")
    # Save VecNormalize statistics
    vec_env.save("vec_normalize_single_piece.pkl")

def eval():
    env = RPSEnv(render_mode="human", size=SIZE)
    vec_env = VecNormalize(DummyVecEnv([lambda: env]), norm_reward=False)
    # Load the trained model
    model = MaskablePPO.load("maskable_ppo_single_piece_rps")
    # Load VecNormalize statistics
    vec_env = VecNormalize.load("vec_normalize_single_piece.pkl", vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    # Watch the agent in action
    obs, info = env.reset()
    for _ in range(100):  # Run for 100 timesteps
        # Compute the action mask
        action_mask = vec_env.envs[0].compute_action_mask()
        action, _ = model.predict(obs, action_masks=action_mask)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated:
            env.reset()
        env.render()


if __name__ == "__main__":
    # train()
    eval()
