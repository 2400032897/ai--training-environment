import argparse
import logging
from flask import Flask, jsonify, request
from environment import GridWorldEnv, EnvironmentConfig
from agent import DQNAgent
from training_pipeline import TrainingPipeline
from grading import GradingSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_server(grid_size=(10,10), num_targets=3):

    app = Flask(__name__)

    config = EnvironmentConfig(
        grid_size=grid_size,
        num_targets=num_targets
    )

    env = GridWorldEnv(config)

    @app.route("/api/health")
    def health():
        return jsonify({
            "status": "healthy",
            "environment": "GridWorldEnv",
            "ready": True
        })

    @app.route("/api/reset", methods=["POST"])
    def reset():
        obs, info = env.reset()
        return jsonify({
            "status": "ok",
            "observation": {
                "grid": obs['grid'].tolist(),
                "agent_position": obs['agent_position'].tolist(),
                "inventory": obs['inventory']
            },
            "info": info
        })

    @app.route("/api/step", methods=["POST"])
    def step():
        action = request.json.get("action", 0)
        obs, reward, done, truncated, info = env.step(action)

        return jsonify({
            "observation": {
                "grid": obs['grid'].tolist(),
                "agent_position": obs['agent_position'].tolist(),
                "inventory": obs['inventory']
            },
            "reward": float(reward),
            "done": bool(done),
            "truncated": bool(truncated),
            "info": info
        })

    return app


def main():

    parser = argparse.ArgumentParser(description="AI Training Environment")

    parser.add_argument("--mode", default="serve", choices=["serve", "train"],
                        help="Run mode: serve (API server) or train (training pipeline)")
    parser.add_argument("--grid-size", nargs=2, type=int, default=[10,10],
                        help="Grid size (width height)")
    parser.add_argument("--num-targets", type=int, default=3,
                        help="Number of targets in environment")
    parser.add_argument("--port", type=int, default=5000,
                        help="Port for API server")
    parser.add_argument("--episodes", type=int, default=50,
                        help="Number of training episodes")
    parser.add_argument("--render-every", type=int, default=0,
                        help="Render environment every N episodes")

    args = parser.parse_args()

    if args.mode == "serve":

        print("Starting AI environment server...")

        app = create_server(
            grid_size=tuple(args.grid_size),
            num_targets=args.num_targets
        )

        app.run(host="0.0.0.0", port=args.port, debug=True)
    
    elif args.mode == "train":
        
        print(f"Starting training with {args.episodes} episodes...")
        
        # Initialize environment
        config = EnvironmentConfig(
            grid_size=tuple(args.grid_size),
            num_targets=args.num_targets
        )
        env = GridWorldEnv(config)
        
        # Initialize agent
        state_size = config.grid_size[0] * config.grid_size[1] + 2 + 2  # flattened grid + position + inventory
        action_size = 5  # 4 movements + 1 interact
        agent = DQNAgent(state_size, action_size)
        
        # Initialize grading system
        grading_system = GradingSystem()
        
        # Create and start training pipeline
        pipeline = TrainingPipeline(env, agent, grading_system)
        report = pipeline.train(
            episodes=args.episodes,
            render_every=args.render_every,
            save_every=max(args.episodes // 5, 1)
        )
        
        print("\n=== Final Report ===")
        print(report)


if __name__ == "__main__":
    main()