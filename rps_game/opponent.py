import numpy as np
from numpy.typing import NDArray

from rps_game.game import Game, Action


class BaseOpponent:
    """
    Does absolutely nothing.
    """
    def respond(self, game: Game, rng: np.random.Generator) -> None:
        _ = rng, game
        return


class PassiveOpponent(BaseOpponent):
    """
    Performs an empty action.
    """
    def respond(self, game: Game, rng: np.random.Generator):
        _ = rng
        if game.is_game_over():
            return
        game.act(None)


class RandomOpponent(BaseOpponent):
    def respond(self, game: Game, rng: np.random.Generator):
        if game.is_game_over():
            return
        actions = list(Action)
        rng.shuffle(actions)
        for action in actions:
            if game.is_action_valid(action):
                game.act(action)
                return
        # if all actions invalid, do nothing
        game.act(None)
