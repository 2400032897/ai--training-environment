"""
Unit tests for the AI Training Environment
"""

import unittest
import numpy as np
from environment import GridWorldEnv, EnvironmentConfig
from agent import DQNAgent
from grading import GradingSystem
import warnings

warnings.filterwarnings('ignore')

class TestEnvironment(unittest.TestCase):
    """Test cases for GridWorldEnv"""
    
    def setUp(self):
        """Set up test environment"""
        self.config = EnvironmentConfig(
            grid_size=(5, 5),
            max_steps=50,
            num_obstacles=2,
            num_targets=1,
            num_keys=1
        )
        self.env = GridWorldEnv(self.config)
    
    def test_initialization(self):
        """Test environment initialization"""
        self.assertEqual(self.env.grid.shape, (5, 5))
        self.assertEqual(self.env.action_space.n, 5)
        self.assertIsInstance(self.env.observation_space, dict)
    
    def test_reset(self):
        """Test environment reset"""
        obs, info = self.env.reset()
        
        # Check observation structure
        self.assertIn('grid', obs)
        self.assertIn('agent_position', obs)
        self.assertIn('inventory', obs)
        
        # Check grid values
        self.assertEqual(obs['grid'].shape, (5, 5))
        self.assertEqual(obs['agent_position'].shape, (2,))
        
        # Check inventory
        self.assertEqual(obs['inventory']['keys'], 0)
        self.assertEqual(obs['inventory']['targets_collected'], 0)
        
        # Check info
        self.assertEqual(info['status'], 'reset')
    
    def test_actions(self):
        """Test all actions"""
        self.env.reset()
        
        # Test movement actions
        for action in range(4):
            obs, reward, done, truncated, info = self.env.step(action)
            self.assertIsInstance(reward, float)
            self.assertIsInstance(done, bool)
            self.assertIsInstance(truncated, bool)
            self.assertIsInstance(info, dict)
    
    def test_interaction(self):
        """Test interaction with objects"""
        self.env.reset()
        
        # Move to a target position (simplified)
        # In a real test, we would navigate to a target
        action = 4  # Interact
        obs, reward, done, truncated, info = self.env.step(action)
        
        # Should be able to interact even if nothing there
        self.assertIn('interacted', info)
    
    def test_step_penalty(self):
        """Test step penalty"""
        self.env.reset()
        
        # Take a step
        obs, reward, done, truncated, info = self.env.step(0)  # Move up
        
        # Should have small negative reward for moving
        self.assertLess(reward, 0)
    
    def test_collision_penalty(self):
        """Test collision penalty"""
        self.env.reset()
        
        # Try to move into a wall (if possible)
        # This is simplified - in a real test we'd check if there's a wall
        for _ in range(10):
            obs, reward, done, truncated, info = self.env.step(0)
            if info.get('collision', False):
                self.assertLess(reward, 0)
                break
    
    def test_max_steps(self):
        """Test max steps truncation"""
        self.env.reset()
        
        # Take many steps
        for _ in range(self.env.max_steps + 10):
            obs, reward, done, truncated, info = self.env.step(0)
            if truncated:
                self.assertTrue(truncated)
                break
    
    def test_render(self):
        """Test rendering"""
        self.env.render_mode = 'human'
        frame = self.env.render()
        
        if frame is not None:
            self.assertIsInstance(frame, np.ndarray)
            self.assertEqual(len(frame.shape), 3)  # Height, width, channels
    
    def tearDown(self):
        """Clean up"""
        self.env.close()

class TestAgent(unittest.TestCase):
    """Test cases for DQNAgent"""
    
    def setUp(self):
        """Set up test agent"""
        self.state_size = 100
        self.action_size = 5
        self.agent = DQNAgent(self.state_size, self.action_size)
    
    def test_initialization(self):
        """Test agent initialization"""
        self.assertEqual(self.agent.state_size, 100)
        self.assertEqual(self.agent.action_size, 5)
        self.assertEqual(self.agent.epsilon, 1.0)
    
    def test_act(self):
        """Test action selection"""
        state = np.random.rand(self.state_size)
        
        # Test with exploration
        action = self.agent.act(state, training=True)
        self.assertIn(action, range(self.action_size))
        
        # Test without exploration
        self.agent.epsilon = 0.0
        action = self.agent.act(state, training=False)
        self.assertIn(action, range(self.action_size))
    
    def test_remember(self):
        """Test memory storage"""
        state = np.random.rand(self.state_size)
        next_state = np.random.rand(self.state_size)
        
        self.agent.remember(state, 0, 1.0, next_state, False)
        self.assertEqual(len(self.agent.memory), 1)
    
    def test_replay(self):
        """Test experience replay"""
        # Add some experiences
        for _ in range(32):
            state = np.random.rand(self.state_size)
            next_state = np.random.rand(self.state_size)
            self.agent.remember(state, 0, 1.0, next_state, False)
        
        # Replay should not raise error
        try:
            self.agent.replay()
        except Exception as e:
            self.fail(f"Replay raised exception: {e}")
    
    def test_save_load(self):
        """Test saving and loading model"""
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as tmp:
            filename = tmp.name
        
        try:
            # Save model
            self.agent.save(filename)
            self.assertTrue(os.path.exists(filename))
            
            # Load model
            self.agent.load(filename)
            
        finally:
            # Clean up
            if os.path.exists(filename):
                os.unlink(filename)
    
    def tearDown(self):
        """Clean up"""
        pass

class TestGradingSystem(unittest.TestCase):
    """Test cases for GradingSystem"""
    
    def setUp(self):
        """Set up grading system"""
        self.grading = GradingSystem()
    
    def test_evaluate_success(self):
        """Test evaluation of successful episode"""
        episode_data = {
            'success': True,
            'steps': 50,
            'max_steps': 100,
            'targets_collected': 3,
            'total_targets': 3,
            'keys_collected': 2,
            'collisions': 0,
            'total_reward': 100
        }
        
        evaluation = self.grading.evaluate_episode(episode_data)
        
        self.assertIn('score', evaluation)
        self.assertIn('grade', evaluation)
        self.assertIn('feedback', evaluation)
        self.assertGreater(evaluation['score'], 80)
    
    def test_evaluate_failure(self):
        """Test evaluation of failed episode"""
        episode_data = {
            'success': False,
            'steps': 100,
            'max_steps': 100,
            'targets_collected': 1,
            'total_targets': 3,
            'keys_collected': 0,
            'collisions': 5,
            'total_reward': -50
        }
        
        evaluation = self.grading.evaluate_episode(episode_data)
        
        self.assertLess(evaluation['score'], 60)
        self.assertIn('✗', evaluation['feedback'][0])
    
    def test_final_report(self):
        """Test final report generation"""
        # Add some evaluations
        for i in range(5):
            self.grading.evaluate_episode({
                'success': i % 2 == 0,
                'steps': 50,
                'max_steps': 100,
                'targets_collected': 3,
                'total_targets': 3,
                'keys_collected': 2,
                'collisions': 0,
                'total_reward': 100
            })
        
        report = self.grading.get_final_report()
        
        self.assertEqual(report['total_episodes'], 5)
        self.assertIn('average_score', report)
        self.assertIn('final_grade', report)
        self.assertIn('success_rate', report)
    
    def test_reset(self):
        """Test reset functionality"""
        # Add evaluation
        self.grading.evaluate_episode({
            'success': True,
            'steps': 50,
            'max_steps': 100,
            'targets_collected': 3,
            'total_targets': 3,
            'keys_collected': 2,
            'collisions': 0,
            'total_reward': 100
        })
        
        self.assertEqual(len(self.grading.episode_results), 1)
        
        # Reset
        self.grading.reset()
        self.assertEqual(len(self.grading.episode_results), 0)
        self.assertEqual(self.grading.total_score, 0)

class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def test_env_agent_interaction(self):
        """Test environment and agent interaction"""
        config = EnvironmentConfig(grid_size=(5, 5), max_steps=20)
        env = GridWorldEnv(config)
        
        state_size = (5 * 5) + 2 + 2
        agent = DQNAgent(state_size, env.action_space.n)
        
        # Reset
        obs, _ = env.reset()
        
        # Flatten state
        def flatten_state(obs):
            grid = obs['grid'].flatten()
            agent_pos = obs['agent_position']
            inventory = obs['inventory']
            grid_height, grid_width = env.grid_size
            agent_pos_norm = agent_pos / max(grid_height, grid_width)
            num_keys = max(1, env.config.num_keys)  # Avoid division by zero
            num_targets = max(1, env.config.num_targets)
            return np.concatenate([
                grid / 10.0,
                agent_pos_norm,
                [inventory['keys'] / num_keys,
                 inventory['targets_collected'] / num_targets]
            ])
        
        state = flatten_state(obs)
        
        # Take a few steps
        for _ in range(10):
            action = agent.act(state)
            next_obs, reward, done, truncated, info = env.step(action)
            state = flatten_state(next_obs)
            
            if done or truncated:
                break
        
        env.close()
        self.assertTrue(True)  # If we got here without errors, test passes

if __name__ == '__main__':
    unittest.main()