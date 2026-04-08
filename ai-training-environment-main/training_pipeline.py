import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
import pickle
import logging
from pathlib import Path
import torch

logger = logging.getLogger(__name__)

class TrainingPipeline:
    """Complete training pipeline for AI agent"""
    
    def __init__(self, env, agent, grading_system):
        self.env = env
        self.agent = agent
        self.grading_system = grading_system
        self.training_history = []
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)
        
    def train(self, episodes=1000, render_every=100, save_every=500, verbose=True):
        """Train the agent"""
        
        for episode in tqdm(range(episodes), desc="Training episodes", disable=not verbose):
            state = self._flatten_state(self.env.reset()[0])
            total_reward = 0
            collisions = 0
            step_count = 0
            
            while True:
                action = self.agent.act(state)
                next_state, reward, done, truncated, info = self.env.step(action)
                total_reward += reward
                
                # Track collisions
                if info.get('collision', False):
                    collisions += 1
                
                next_state_flat = self._flatten_state(next_state)
                self.agent.remember(state, action, reward, next_state_flat, done or truncated)
                
                state = next_state_flat
                step_count += 1
                
                if done or truncated:
                    break
                
                # Train agent
                self.agent.replay()
            
            # Update target model periodically
            if episode % 10 == 0:
                self.agent.update_target_model()
            
            # Evaluate episode
            episode_data = {
                'episode': episode,
                'success': info.get('success', False),
                'steps': step_count,
                'max_steps': self.env.max_steps,
                'targets_collected': self.env.inventory['targets_collected'],
                'total_targets': self.env.config.num_targets,
                'keys_collected': self.env.inventory['keys'],
                'collisions': collisions,
                'total_reward': total_reward,
                'epsilon': self.agent.epsilon
            }
            
            evaluation = self.grading_system.evaluate_episode(episode_data)
            self.training_history.append(evaluation)
            
            # Log progress
            if verbose and episode % 10 == 0:
                logger.info(f"Episode {episode}: Score={evaluation['score']:.2f}, "
                          f"Grade={evaluation['grade']}, "
                          f"Success={episode_data['success']}, "
                          f"Epsilon={self.agent.epsilon:.3f}")
            
            # Render occasionally
            if render_every and episode % render_every == 0:
                self.env.render_mode = 'human'
                self.env.render()
                self.env.render_mode = None
            
            # Save checkpoint
            if save_every and episode % save_every == 0 and episode > 0:
                self.save_checkpoint(episode)
        
        return self.grading_system.get_final_report()
    
    def _flatten_state(self, state_dict):
        """Convert dictionary state to flat array for neural network"""
        grid = state_dict['grid'].flatten()
        agent_pos = state_dict['agent_position']
        inventory = state_dict['inventory']
        
        # Normalize positions
        grid_height, grid_width = self.env.grid_size
        agent_pos_norm = agent_pos / max(grid_height, grid_width)
        
        # Avoid division by zero
        num_keys = max(1, self.env.config.num_keys)
        num_targets = max(1, self.env.config.num_targets)
        
        state = np.concatenate([
            grid / 10.0,  # Normalize grid values
            agent_pos_norm,
            [inventory['keys'] / num_keys,
             inventory['targets_collected'] / num_targets]
        ])
        
        return state
    
    def save_checkpoint(self, episode):
        """Save model checkpoint"""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_episode_{episode}.pt"
        
        checkpoint = {
            'episode': episode,
            'model_state_dict': self.agent.model.state_dict(),
            'optimizer_state_dict': self.agent.optimizer.state_dict(),
            'epsilon': self.agent.epsilon,
            'training_history': self.training_history[-100:],  # Save last 100 episodes
            'config': {
                'grid_size': self.env.config.grid_size,
                'num_targets': self.env.config.num_targets,
                'num_keys': self.env.config.num_keys
            }
        }
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path)
        self.agent.model.load_state_dict(checkpoint['model_state_dict'])
        self.agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.agent.epsilon = checkpoint['epsilon']
        self.agent.update_target_model()
        logger.info(f"Loaded checkpoint from episode {checkpoint['episode']}")
        return checkpoint['episode']
    
    def evaluate(self, episodes=10, render=False):
        """Evaluate trained agent without exploration"""
        original_epsilon = self.agent.epsilon
        self.agent.epsilon = 0.0  # No exploration
        
        if render:
            self.env.render_mode = 'human'
        
        results = []
        for episode in range(episodes):
            state = self._flatten_state(self.env.reset()[0])
            total_reward = 0
            step_count = 0
            collisions = 0
            
            while True:
                if render:
                    self.env.render()
                
                action = self.agent.act(state, training=False)
                next_state, reward, done, truncated, info = self.env.step(action)
                total_reward += reward
                
                if info.get('collision', False):
                    collisions += 1
                
                state = self._flatten_state(next_state)
                step_count += 1
                
                if done or truncated:
                    break
            
            results.append({
                'episode': episode,
                'success': info.get('success', False),
                'steps': step_count,
                'total_reward': total_reward,
                'collisions': collisions,
                'targets_collected': self.env.inventory['targets_collected'],
                'keys_collected': self.env.inventory['keys']
            })
            
            if render:
                logger.info(f"Evaluation Episode {episode}: Success={results[-1]['success']}, "
                          f"Steps={step_count}, Reward={total_reward:.2f}")
        
        if render:
            self.env.render_mode = None
        
        self.agent.epsilon = original_epsilon
        
        # Generate evaluation summary
        success_rate = sum(1 for r in results if r['success']) / len(results)
        avg_steps = sum(r['steps'] for r in results) / len(results)
        avg_reward = sum(r['total_reward'] for r in results) / len(results)
        
        summary = {
            'success_rate': success_rate,
            'avg_steps': avg_steps,
            'avg_reward': avg_reward,
            'results': results
        }
        
        return summary
    
    def save_training_history(self, filename=None):
        """Save training history to file"""
        if filename is None:
            filename = f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        logger.info(f"Training history saved to {filename}")
        return filename