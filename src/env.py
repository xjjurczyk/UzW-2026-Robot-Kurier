import random
import numpy as np


class CourierEnv:
    EMPTY = 0
    WALL = 1
    TRAP = 2
    CHARGER = 3
    PACKAGE = 4
    GOAL = 5

    def __init__(self, grid=None, start_pos=(0, 0), max_energy=15, seed=None):
        if grid is None:
            self.grid = np.array([
                [0, 0, 0, 1, 0, 0],
                [0, 1, 0, 1, 4, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 3, 0, 1, 2, 0],
                [0, 0, 2, 0, 0, 5],
            ], dtype=int)
        else:
            self.grid = np.array(grid, dtype=int)

        self.height, self.width = self.grid.shape
        self.start_pos = start_pos
        self.max_energy = max_energy
        self.action_space_size = 4
        self.rng = random.Random(seed)
        self.reset()

    def set_seed(self, seed):
        self.rng = random.Random(seed)

    def reset(self):
        self.x, self.y = self.start_pos
        self.energy = self.max_energy
        self.has_package = 0
        self.done = False
        return self._get_state()

    def _get_state(self):
        return (self.x, self.y, self.energy, self.has_package)

    def step(self, action):
        if self.done:
            raise ValueError("Epizod jest juz zakonczony. Wywolaj reset().")

        if action not in (0, 1, 2, 3):
            raise ValueError("Niepoprawna akcja. Dozwolone: 0, 1, 2, 3.")

        next_x, next_y = self.x, self.y

        if action == 0:
            next_y -= 1
        elif action == 1:
            next_y += 1
        elif action == 2:
            next_x -= 1
        elif action == 3:
            next_x += 1

        if 0 <= next_x < self.width and 0 <= next_y < self.height:
            if self.grid[next_y, next_x] != self.WALL:
                self.x, self.y = next_x, next_y

        self.energy -= 1
        cell = self.grid[self.y, self.x]

        reward = -1
        info = {"result": "ongoing"}

        if cell == self.TRAP:
            reward = -100
            self.done = True
            info["result"] = "trap"
        elif cell == self.GOAL and self.has_package == 1:
            reward = 100
            self.done = True
            info["result"] = "success"
        else:
            if cell == self.CHARGER:
                self.energy = self.max_energy

            if cell == self.PACKAGE and self.has_package == 0:
                self.has_package = 1
                reward = 10

            if self.energy <= 0:
                reward = -100
                self.done = True
                info["result"] = "out_of_energy"

        return self._get_state(), reward, self.done, info