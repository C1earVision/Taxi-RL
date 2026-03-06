import gymnasium as gym
from gymnasium import spaces
import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

Point = namedtuple('Point', 'x, y')
WHITE = (255, 255, 255)
RED = (200, 0, 0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
BLACK = (0, 0, 0)
GREEN = (0, 200, 0)
BLOCK_SIZE = 20
SPEED = 40


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


class TaxiGameEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, width=640, height=480):
        super(TaxiGameEnv, self).__init__()

        self.width = width
        self.height = height


        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(11,),  
            dtype=np.float32,
        )

        self.display = None
        self.clock = None

        self.reset()

    def reset(self, seed=None):
        super().reset(seed=seed)

        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2, self.height // 2)
        self.taxi = [self.head,
                      Point(self.head.x - BLOCK_SIZE, self.head.y)]
        self.score = 0
        self.food = None
        self.food_type = 0  
        self._place_food()
        self.frame_iteration = 0

        return self._get_state(), {}

    def step(self, action):
        self.frame_iteration += 1

        self._move(action)
        self.taxi.insert(0, self.head)

        reward = 0
        done = False
        if self.is_collision():
            done = True
            reward = -10
            return self._get_state(), reward, done, False, {"score": self.score}

        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food(toggle=True)

        while len(self.taxi) > 2:
            self.taxi.pop()

        return self._get_state(), reward, done, False, {"score": self.score}

    def render(self, mode="human"):
        if self.display is None:
            pygame.init()
            self.display = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("taxi")
            self.clock = pygame.time.Clock()

        self.display.fill(BLACK)

        # Draw taxi
        for pt in self.taxi:
            pygame.draw.rect(self.display, BLUE1, pygame.Rect(
                pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, BLUE2, pygame.Rect(
                pt.x + 4, pt.y + 4, 12, 12))

        # Draw food (alternates between square and inverted triangle)
        if self.food_type == 0:
            # Red square
            pygame.draw.rect(self.display, RED, pygame.Rect(
                self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        else:
            # Green inverted triangle (pointing down)
            points = [
                (self.food.x, self.food.y),  # Top-left
                (self.food.x + BLOCK_SIZE, self.food.y),  # Top-right
                (self.food.x + BLOCK_SIZE // 2,
                 self.food.y + BLOCK_SIZE)  # Bottom-center
            ]
            pygame.draw.polygon(self.display, GREEN, points)

        # Draw score
        font = pygame.font.Font('arial.ttf', 25)
        text = font.render(f"Score: {self.score}", True, WHITE)
        self.display.blit(text, [0, 0])

        pygame.display.flip()
        self.clock.tick(SPEED)

    def close(self):
        if self.display is not None:
            pygame.quit()
            self.display = None

    def _place_food(self, toggle=False):
        if toggle:
            # Toggle food type when eating food (not on initial placement)
            self.food_type = 1 - self.food_type
        x = random.randint(0, (self.width - BLOCK_SIZE) //
                           BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.height - BLOCK_SIZE) //
                           BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.taxi:
            self._place_food(toggle=False)  # Don't toggle again on retry

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        # Hits boundary
        if pt.x >= self.width or pt.x < 0 or pt.y >= self.height or pt.y < 0:
            return True
        # Hits itself
        if pt in self.taxi[1:]:
            return True
        return False

    def _move(self, action):
        # Actions: [straight, right, left]
        clock_wise = [Direction.RIGHT, Direction.DOWN,
                      Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        # Default to current direction
        new_dir = clock_wise[idx]

        if action == 0:  # Straight
            new_dir = clock_wise[idx]
        elif action == 1:  # Right
            new_dir = clock_wise[(idx + 1) % 4]
        elif action == 2:  # Left
            new_dir = clock_wise[(idx - 1) % 4]
        # Turn left

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)

    def _get_state(self):
        # Game state representation: direction, food location, danger indicators
        danger_straight = self.is_collision(
            self._next_head_point(self.direction))
        danger_right = self.is_collision(
            self._next_head_point(self._turn_right()))
        danger_left = self.is_collision(
            self._next_head_point(self._turn_left()))

        dir_right = self.direction == Direction.RIGHT
        dir_left = self.direction == Direction.LEFT
        dir_up = self.direction == Direction.UP
        dir_down = self.direction == Direction.DOWN

        food_right = self.food.x > self.head.x
        food_left = self.food.x < self.head.x
        food_up = self.food.y < self.head.y
        food_down = self.food.y > self.head.y

        return np.array([
            danger_straight, danger_right, danger_left,
            dir_right, dir_left, dir_up, dir_down,
            food_right, food_left, food_up, food_down
        ], dtype=np.float32)

    def _next_head_point(self, direction):
        x = self.head.x
        y = self.head.y
        if direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif direction == Direction.UP:
            y -= BLOCK_SIZE
        return Point(x, y)

    def _turn_right(self):
        clock_wise = [Direction.RIGHT, Direction.DOWN,
                      Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)
        return clock_wise[(idx + 1) % 4]

    def _turn_left(self):
        clock_wise = [Direction.RIGHT, Direction.DOWN,
                      Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)
        return clock_wise[(idx - 1) % 4]
