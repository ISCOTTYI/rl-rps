from gymnasium.envs.registration import register
from rps_game.envs.game_env import RPSEnv

register(
    id="rps_game/RPS-v0",
    entry_point="rps_game.envs:RPSEnv",
)
