import json
import base64
import numpy as np
import cv2
from flask import Flask, request, jsonify
from flask_cors import CORS
import logging

logger = logging.getLogger(__name__)

class OpenEnvServer:
    """OpenEnv API server for automatic evaluation"""
    
    def __init__(self, env, agent, grading_system, host='0.0.0.0', port=5000):
        self.app = Flask(__name__)
        CORS(self.app)
        self.env = env
        self.agent = agent
        self.grading_system = grading_system
        self.host = host
        self.port = port
        self.current_episode = None
        self._setup_routes()
    
    def _setup_routes(self):
        """Setup API routes"""
        
        @self.app.route('/api/reset', methods=['POST', 'GET'])
        def reset():
            """Reset environment"""
            try:
                obs, info = self.env.reset()
                self.current_episode = {
                    'state': obs,
                    'steps': 0,
                    'total_reward': 0,
                    'collisions': 0,
                    'info': info
                }
                return jsonify({
                    'status': 'reset',
                    'observation': self._serialize_observation(obs),
                    'info': info
                })
            except Exception as e:
                logger.error(f"Error in reset: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/step', methods=['POST'])
        def step():
            """Execute an action"""
            if not self.current_episode:
                return jsonify({'error': 'Environment not reset. Call /api/reset first.'}), 400
            
            try:
                data = request.json
                if not data:
                    return jsonify({'error': 'No JSON data provided'}), 400
                
                action = data.get('action')
                if action is None:
                    return jsonify({'error': 'Action required'}), 400
                
                if action not in range(self.env.action_space.n):
                    return jsonify({'error': f'Invalid action. Must be 0-{self.env.action_space.n-1}'}), 400
                
                next_state, reward, done, truncated, info = self.env.step(action)
                
                self.current_episode['state'] = next_state
                self.current_episode['steps'] += 1
                self.current_episode['total_reward'] += reward
                
                if info.get('collision', False):
                    self.current_episode['collisions'] += 1
                
                response = {
                    'observation': self._serialize_observation(next_state),
                    'reward': float(reward),
                    'done': bool(done),
                    'truncated': bool(truncated),
                    'info': info,
                    'step': self.current_episode['steps']
                }
                
                if done or truncated:
                    # Evaluate episode
                    evaluation = self.grading_system.evaluate_episode({
                        'success': info.get('success', False),
                        'steps': self.current_episode['steps'],
                        'max_steps': self.env.max_steps,
                        'targets_collected': self.env.inventory['targets_collected'],
                        'total_targets': self.env.config.num_targets,
                        'keys_collected': self.env.inventory['keys'],
                        'collisions': self.current_episode['collisions'],
                        'total_reward': self.current_episode['total_reward']
                    })
                    response['evaluation'] = evaluation
                    response['episode_complete'] = True
                    self.current_episode = None
                
                return jsonify(response)
                
            except Exception as e:
                logger.error(f"Error in step: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/state', methods=['GET'])
        def get_state():
            """Get current state"""
            if not self.current_episode:
                return jsonify({'error': 'Environment not reset'}), 400
            
            return jsonify({
                'state': self._serialize_observation(self.current_episode['state']),
                'steps': self.current_episode['steps'],
                'total_reward': self.current_episode['total_reward'],
                'collisions': self.current_episode['collisions']
            })
        
        @self.app.route('/api/render', methods=['GET'])
        def render():
            """Get rendered image"""
            try:
                img_array = self.env.render()
                if img_array is not None:
                    # Convert to PNG and encode as base64
                    _, buffer = cv2.imencode('.png', cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    return jsonify({'image': img_base64, 'format': 'png'})
                return jsonify({'error': 'Render not available'}), 400
            except Exception as e:
                logger.error(f"Error in render: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/evaluate', methods=['POST'])
        def evaluate():
            """Run full evaluation"""
            try:
                data = request.json or {}
                episodes = data.get('episodes', 10)
                render = data.get('render', False)
                
                logger.info(f"Starting evaluation for {episodes} episodes")
                
                # Reset grading system
                self.grading_system.reset()
                
                # Run evaluation episodes
                results = []
                for ep_num in range(episodes):
                    state = self.env.reset()[0]
                    total_reward = 0
                    steps = 0
                    collisions = 0
                    targets_collected = 0
                    keys_collected = 0
                    
                    while True:
                        # Use random actions for evaluation
                        action = self.env.action_space.sample()
                        next_state, reward, done, truncated, info = self.env.step(action)
                        total_reward += reward
                        steps += 1
                        
                        if info.get('collision', False):
                            collisions += 1
                        
                        if done or truncated:
                            targets_collected = self.env.inventory['targets_collected']
                            keys_collected = self.env.inventory['keys']
                            
                            results.append({
                                'episode': ep_num,
                                'success': info.get('success', False),
                                'steps': steps,
                                'total_reward': float(total_reward),
                                'collisions': collisions,
                                'targets_collected': targets_collected,
                                'keys_collected': keys_collected
                            })
                            
                            # Evaluate this episode
                            self.grading_system.evaluate_episode({
                                'success': info.get('success', False),
                                'steps': steps,
                                'max_steps': self.env.max_steps,
                                'targets_collected': targets_collected,
                                'total_targets': self.env.config.num_targets,
                                'keys_collected': keys_collected,
                                'collisions': collisions,
                                'total_reward': total_reward
                            })
                            break
                
                # Generate final report
                report = self.grading_system.get_final_report()
                report['evaluation_episodes'] = results
                
                logger.info(f"Evaluation complete: Grade={report['final_grade']}, "
                          f"Success Rate={report['success_rate']:.2%}")
                
                return jsonify(report)
                
            except Exception as e:
                logger.error(f"Error in evaluate: {e}")
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/api/action_space', methods=['GET'])
        def get_action_space():
            """Get action space information"""
            return jsonify({
                'n': self.env.action_space.n,
                'actions': {
                    0: 'up',
                    1: 'down',
                    2: 'left',
                    3: 'right',
                    4: 'interact'
                }
            })
        
        @self.app.route('/api/observation_space', methods=['GET'])
        def get_observation_space():
            """Get observation space information"""
            return jsonify({
                'type': 'dict',
                'spaces': {
                    'grid': {
                        'shape': list(self.env.grid_size),
                        'dtype': 'int32'
                    },
                    'agent_position': {
                        'shape': [2],
                        'dtype': 'int32'
                    },
                    'inventory': {
                        'keys': self.env.config.num_keys,
                        'targets_collected': self.env.config.num_targets
                    }
                }
            })
        
        @self.app.route('/api/health', methods=['GET'])
        def health():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'environment': 'GridWorldEnv',
                'agent': 'DQNAgent',
                'ready': True
            })
    
    def _serialize_observation(self, obs):
        """Convert observation to serializable format"""
        return {
            'grid': obs['grid'].tolist(),
            'agent_position': obs['agent_position'].tolist(),
            'inventory': obs['inventory']
        }
    
    def run(self, debug=False, use_reloader=False):
        """Run the server"""
        logger.info(f"Starting OpenEnv API server on {self.host}:{self.port}")
        logger.info(f"API endpoints available at http://{self.host}:{self.port}/api/")
        self.app.run(host=self.host, port=self.port, debug=debug, use_reloader=use_reloader)

# Standalone server runner
if __name__ == "__main__":
    import sys
    import os
    
    # Add parent directory to path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from environment import GridWorldEnv, EnvironmentConfig
    from agent import DQNAgent
    from grading import GradingSystem
    
    # Setup environment
    config = EnvironmentConfig()
    env = GridWorldEnv(config)
    
    # Calculate state size
    state_size = (config.grid_size[0] * config.grid_size[1]) + 2 + 2
    agent = DQNAgent(state_size, env.action_space.n)
    
    # Setup grading system
    grading_system = GradingSystem()
    
    # Create and run server
    server = OpenEnvServer(env, agent, grading_system)
    server.run(debug=True, use_reloader=False)