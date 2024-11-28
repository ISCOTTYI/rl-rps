import os
from enum import Enum
import gymnasium as gym
from gymnasium import spaces
import pygame
import numpy as np


"""
Two pieces of the same type cannot be on top of each other irrespective of team.
Two pieces of opposing teams that can play RPS can be ontop of each other and the
winning piece annihilates the loosing piece. Each round one player moves one
piece.
"""

class Directions(Enum):
    # access via e.g. Directions.stay.value
    RIGHT = 0
    UP = 1
    LEFT = 2
    DOWN = 3


class Pieces(Enum):
    EMPTY = 0
    ROCK = 1
    PAPER = 2
    SCISSORS = 3


class RPSEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array", "console"],
        "render_fps": 4
    }

    def __init__(self, render_mode=None, size=4):
        # if render_mode != "console":
        #     raise NotImplementedError()
        self.size = size  # The size of the square grid
        self.window_size = 512  # The size of the PyGame window
        self.n_directions = 4
        self.types = [e.value for e in Pieces if e != Pieces.EMPTY]

        """
        Observation space:
        ------------------
        size x size,
        Elements are 0-empty, 1/4-rock, 2/5-paper, 3/6-scissors
        for players 0/1
        """
        self.observation_space = spaces.Box(low=0, high=6,
                                            shape=(size, size), dtype=np.int8)

        # Internal storage
        self.pos0 = None
        self.type0 = None
        self.pos1 = None
        self.type1 = None
        self.game_over = False

        """
        Action space:
        -------------
        An action is one player moving one piece or converting a piece cyclic.
        Direction moves are 0-3, 4 is conversion
        """
        self.action_space = spaces.Discrete(self.n_directions+1)
        self._dir_to_displace_vec = {
            Directions.RIGHT.value: np.array([0, 1]), # + one column
            Directions.UP.value: np.array([1, 0]), # + one row
            Directions.LEFT.value: np.array([0, -1]),
            Directions.DOWN.value: np.array([-1, 0]),
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        if render_mode == "human":
            self._load_render_assets()

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None
        self.t = 0

        self.DEBUG_reward = 0

    def _get_obs(self):
        obs = np.zeros(self.observation_space.shape)
        if self.pos0 is not None:
            obs[self.pos0[0], self.pos0[1]] = self.type0
        if self.pos1 is not None:
            obs[self.pos1[0], self.pos1[1]] = self.type1+3
        return obs

    def _get_info(self):
        return {"time": self.t}

    def _init_state_random(self, seed=None):
        # Seed self.np_random
        super().reset(seed=seed)
        # Sample positions
        all_coords = [[x, y] for x in range(self.size) for y in range(self.size)]
        self.np_random.shuffle(all_coords)
        self.pos0, self.pos1 = all_coords[:2]
        # Sample types
        self.type0, self.type1 = self.np_random.choice(self.types, size=2)

    def reset(self, seed=None, options=None):
        print(f"reset at {self.t} :: reward = {self.DEBUG_reward}")
        self.DEBUG_reward = 0
        if options is None:
            self._init_state_random(seed=seed)
        else:
            raise NotImplementedError()
        self.game_over = False
        self.t = 0
        observation = self._get_obs()
        info = self._get_info()
        self.render()
        return observation, info
    
    def move_valid(self, new_pos):
        """
        Rules:
        ------
        Player 0 is controlled, only one piece in a position,
        two pieces of the same type cannot be on the same position (irrespective
        of team), don't move outside grid
        """
        out_of_bounds = np.any((new_pos < 0) | (new_pos >= self.size))
        occupied = np.all(new_pos == self.pos1)
        not_fightable = bool(self.type0 == self.type1)
        if out_of_bounds:
            return False
        if occupied and not_fightable:
            return False
        return True

    def compute_action_mask(self):
        mask = np.zeros(self.action_space.n, dtype=bool)
        for action in np.arange(self.action_space.n):
            if 0 <= action <= 3: # move
                new_pos = self._compute_move(action)
                mask[action] = self.move_valid(new_pos)
            else:
                mask[action] = True
        if not np.any(mask): # no possible moves
            raise EnvironmentError("No move possible.")
        return mask
    
    @staticmethod
    def handle_rps_fight(player_piece, opponent_piece):
        """
        Pieces are 0 - empty, 1 - rock, 2 - paper, 3 - scissors
        Returns:
            1 if player won, -1 if opponent won or 0 if tie or either was empty
        """
        p, o = player_piece, opponent_piece # alias
        return np.sign(p * o * ((p - o + 4) % 3 - 1))
    
    def _compute_move(self, direction_action):
        # Direction is 0, 1, 2, 3
        displace_vec = self._dir_to_displace_vec[int(direction_action)]
        new_pos = self.pos0 + displace_vec
        return new_pos

    def _compute_piece_conversion(self):
        return self.type0 % 3 + 1
        
    def step(self, action):
        """
        Action must be element of action_space.
        """
        reward = 0
        # Move
        if 0 <= action <= 3:
            new_pos = self._compute_move(action)
            if not self.move_valid(new_pos):
                raise ValueError(f"Invalid move in direction {self._dir_to_displace_vec[action]}")
            self.pos0 = new_pos
        else:
            self.type0 = self._compute_piece_conversion()
        # Collision
        if np.all(self.pos0 == self.pos1):
            player0_won = RPSEnv.handle_rps_fight(self.type0, self.type1) == 1
            self.game_over = True
            # Reward
            if player0_won:
                self.pos1 = None
                self.type1 = None
                reward += 1
            else:
                self.pos0 = None
                self.type0 = None
                reward -=1
            print(f"Game over? {self.game_over} Player 0 won? {player0_won}")
        else:
            reward -= 0.01 # time penalty
        self.DEBUG_reward += reward
        observation = self._get_obs()
        info = self._get_info()
        self.render()
        self.t += 1
        return observation, reward, self.game_over, False, info

    def render(self):
        if self.render_mode == "human":
            return self._render_frame()
        elif self.render_mode == "console":
            return self._render_console()
    
    def _render_console(self):
        print(self.state)
    
    def _load_render_assets(self):
        asset_base = "rps_game/envs/assets"
        cell_size = self.window_size // self.size
        self.images = {
            1: pygame.image.load(os.path.join(asset_base, "rock.png")),
            2: pygame.image.load(os.path.join(asset_base, "paper.png")),
            3: pygame.image.load(os.path.join(asset_base, "scissors.png"))
        }
        for key, image in self.images.items():
            self.images[key] = pygame.transform.scale(image, (cell_size // 2, cell_size // 2))
    
    def _render_frame(self):
        if self.window is None:
            pygame.init()
            pygame.display.init()
            # Increase window width for scoreboard
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None:
            self.clock = pygame.time.Clock()
        colors = [(31, 119, 180), (214, 39, 40)]  # tab:blue and tab:red
        bg_color = (255, 255, 255)  # White background
        grid_color = (200, 200, 200)  # Light gray grid
        cell_size = self.window_size // self.size
        self.window.fill(bg_color)
        # Draw grid
        for x in range(self.size + 1):
            pygame.draw.line(self.window, grid_color, (x * cell_size, 0), (x * cell_size, self.window_size))
            pygame.draw.line(self.window, grid_color, (0, x * cell_size), (self.window_size, x * cell_size))
        # Draw pieces
        if self.pos0 is not None:
            p0x, p0y = self.pos0
            center = (p0y * cell_size + cell_size // 2, p0x * cell_size + cell_size // 2)
            pygame.draw.circle(self.window, colors[0], center, cell_size // 3)
            image = self.images[self.type0]
            image_rect = image.get_rect(center=center)
            self.window.blit(image, image_rect)
        if self.pos1 is not None:
            p1x, p1y = self.pos1
            center = (p1y * cell_size + cell_size // 2, p1x * cell_size + cell_size // 2)
            pygame.draw.circle(self.window, colors[1], center, cell_size // 3)
            image = self.images[self.type1]
            image_rect = image.get_rect(center=center)
            self.window.blit(image, image_rect)
        # Update display and manage frame rate
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])
        if self.game_over:
            winner = 0 if self.pos1 is None else 1
            print(f"Game over! Player {winner} won!")
        # Handle events to keep the window responsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
