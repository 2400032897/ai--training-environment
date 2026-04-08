import numpy as np
from dataclasses import dataclass, field
import cv2

@dataclass
class EnvironmentConfig:
    grid_size: tuple = (10, 10)
    num_targets: int = 3
    num_obstacles: int = 0
    num_keys: int = 0
    max_steps: int = 200


class ActionSpace:
    def __init__(self, n):
        self.n = n

    def sample(self):
        return np.random.randint(self.n)


class GridWorldEnv:

    def __init__(self, config: EnvironmentConfig):
        self.config = config
        self.grid_size = config.grid_size
        self.num_targets = config.num_targets
        self.num_obstacles = config.num_obstacles
        self.num_keys = config.num_keys
        self.max_steps = config.max_steps
        
        self.action_space = ActionSpace(5)  # 4 movements + 1 interact
        self.observation_space = {
            'grid': {'shape': self.grid_size, 'dtype': 'int32'},
            'agent_position': {'shape': (2,), 'dtype': 'int32'},
            'inventory': {'keys': self.num_keys, 'targets': self.num_targets}
        }
        self.render_mode: str | None = None
        
        # Initialize grid
        self.grid = np.zeros(self.grid_size, dtype=np.int32)
        self.agent_pos = np.array([0, 0])
        self.targets = []
        self.obstacles = []
        self.keys = []
        self.inventory = {'keys': 0, 'targets_collected': 0}
        self.steps = 0
        self.targets_collected = 0
        self.keys_collected = 0
        self.collisions = 0

        self.reset()

    def reset(self):
        """Reset environment and return observation and info"""
        self.agent_pos = np.array([0, 0])
        self.inventory = {'keys': 0, 'targets_collected': 0}
        self.steps = 0
        self.targets_collected = 0
        self.keys_collected = 0
        self.collisions = 0
        
        # Create grid
        self.grid = np.zeros(self.grid_size, dtype=np.int32)
        
        # Place targets
        self.targets = []
        for _ in range(self.num_targets):
            target_pos = np.array([
                np.random.randint(1, self.grid_size[0]),
                np.random.randint(1, self.grid_size[1])
            ])
            self.targets.append(target_pos)
            self.grid[tuple(target_pos)] = 2  # Mark target
        
        # Place obstacles
        self.obstacles = []
        for _ in range(self.num_obstacles):
            obs_pos = np.array([
                np.random.randint(1, self.grid_size[0]),
                np.random.randint(1, self.grid_size[1])
            ])
            if not np.array_equal(obs_pos, self.agent_pos):
                self.obstacles.append(obs_pos)
                self.grid[tuple(obs_pos)] = 3  # Mark obstacle
        
        # Place keys
        self.keys = []
        for _ in range(self.num_keys):
            key_pos = np.array([
                np.random.randint(1, self.grid_size[0]),
                np.random.randint(1, self.grid_size[1])
            ])
            if not np.array_equal(key_pos, self.agent_pos):
                self.keys.append(key_pos)
                self.grid[tuple(key_pos)] = 4  # Mark key
        
        self.grid[tuple(self.agent_pos)] = 1  # Mark agent
        
        obs = self._get_observation()
        info = {'status': 'reset'}
        return obs, info

    def step(self, action):
        """Execute action and return observation, reward, done, truncated, info"""
        old_pos = self.agent_pos.copy()
        reward = -0.01  # Small penalty for each step
        truncated = False
        done = False
        info = {'collision': False, 'interacted': False}
        
        # Handle movement actions (0-3)
        if action < 4:
            if action == 0:  # Move up
                self.agent_pos[0] -= 1
            elif action == 1:  # Move down
                self.agent_pos[0] += 1
            elif action == 2:  # Move left
                self.agent_pos[1] -= 1
            elif action == 3:  # Move right
                self.agent_pos[1] += 1
            
            # Boundary checking
            self.agent_pos[0] = max(0, min(self.grid_size[0]-1, self.agent_pos[0]))
            self.agent_pos[1] = max(0, min(self.grid_size[1]-1, self.agent_pos[1]))
            
            # Check for collision with obstacle
            if np.any([np.array_equal(self.agent_pos, obs) for obs in self.obstacles]):
                self.agent_pos = old_pos
                info['collision'] = True
                reward -= 0.1
                self.collisions += 1
        
        elif action == 4:  # Interact action
            info['interacted'] = True
            # Check if on a target
            for i, target in enumerate(self.targets):
                if np.array_equal(self.agent_pos, target):
                    reward += 1.0
                    self.targets_collected += 1
                    self.inventory['targets_collected'] += 1
                    break
            
            # Check if on a key
            for key in self.keys:
                if np.array_equal(self.agent_pos, key):
                    reward += 0.5
                    self.keys_collected += 1
                    self.inventory['keys'] += 1
                    break
        
        # Simple check for success (collected all targets)
        if self.targets_collected >= len(self.targets) and len(self.targets) > 0:
            done = True
            reward += 5.0
        
        self.steps += 1
        if self.steps >= self.max_steps:
            truncated = True
        
        self.grid = np.zeros(self.grid_size, dtype=np.int32)
        self.grid[tuple(self.agent_pos)] = 1
        for target in self.targets:
            self.grid[tuple(target)] = 2
        for obs_pos in self.obstacles:
            self.grid[tuple(obs_pos)] = 3
        for key in self.keys:
            self.grid[tuple(key)] = 4
        
        obs = self._get_observation()
        return obs, reward, done, truncated, info

    def _get_observation(self):
        """Get current observation"""
        return {
            'grid': self.grid.copy(),
            'agent_position': self.agent_pos.copy(),
            'inventory': self.inventory.copy()
        }

    def _get_state(self):
        """Get flattened state for simple agent"""
        return np.array(list(self.agent_pos) + [len(self.targets)], dtype=np.float32)

    def render(self):
        """Render environment as RGB array"""
        if self.render_mode != 'rgb_array':
            return None
        
        cell_size = 30
        height = self.grid_size[0] * cell_size
        width = self.grid_size[1] * cell_size
        
        frame = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # Draw grid
        for i in range(self.grid_size[0] + 1):
            cv2.line(frame, (0, i * cell_size), (width, i * cell_size), (0, 0, 0), 1)
        for j in range(self.grid_size[1] + 1):
            cv2.line(frame, (j * cell_size, 0), (j * cell_size, height), (0, 0, 0), 1)
        
        # Draw targets (green)
        for target in self.targets:
            y, x = target
            cv2.rectangle(frame, 
                         (x * cell_size, y * cell_size),
                         ((x + 1) * cell_size, (y + 1) * cell_size),
                         (0, 255, 0), -1)
        
        # Draw obstacles (red)
        for obs_pos in self.obstacles:
            y, x = obs_pos
            cv2.rectangle(frame,
                         (x * cell_size, y * cell_size),
                         ((x + 1) * cell_size, (y + 1) * cell_size),
                         (0, 0, 255), -1)
        
        # Draw keys (yellow)
        for key in self.keys:
            y, x = key
            cv2.circle(frame,
                      ((x + 1) * cell_size // 2, (y + 1) * cell_size // 2),
                      5, (0, 255, 255), -1)
        
        # Draw agent (blue)
        y, x = self.agent_pos
        cv2.rectangle(frame,
                     (x * cell_size + 5, y * cell_size + 5),
                     ((x + 1) * cell_size - 5, (y + 1) * cell_size - 5),
                     (255, 0, 0), -1)
        
        return frame

    def close(self):
        """Close environment"""
        pass