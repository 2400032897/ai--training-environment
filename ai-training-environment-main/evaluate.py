import argparse
import logging
import torch
from environment import GridWorldEnv, EnvironmentConfig
from agent import DQNAgent
from training_pipeline import TrainingPipeline
from grading import GradingSystem

logging.basicConfig(level=logging.INFO)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Trained Agent")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--render", action="store_true", help="Render evaluation")
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=torch.device('cpu'), weights_only=False)
    cfg = checkpoint.get('config', {})
    
    config = EnvironmentConfig(
        grid_size=cfg.get('grid_size', (10, 10)),
        num_targets=cfg.get('num_targets', 3),
        num_keys=cfg.get('num_keys', 0)
    )
    env = GridWorldEnv(config)
    
    state_size = config.grid_size[0] * config.grid_size[1] + 2 + 2
    action_size = 5
    agent = DQNAgent(state_size, action_size)
    
    grading_system = GradingSystem()
    pipeline = TrainingPipeline(env, agent, grading_system)
    
    pipeline.load_checkpoint(args.checkpoint)
    
    print(f"Evaluating for {args.episodes} episodes...")
    summary = pipeline.evaluate(episodes=args.episodes, render=args.render)
    
    print("\n=== Evaluation Summary ===")
    print(f"Success Rate: {summary['success_rate'] * 100:.1f}%")
    print(f"Average Steps: {summary['avg_steps']:.1f}")
    print(f"Average Reward: {summary['avg_reward']:.2f}")

if __name__ == "__main__":
    main()
