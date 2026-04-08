from typing import Dict, Any, List, Optional
import json
from datetime import datetime

class GradingSystem:
    """Grading system for evaluating agent performance"""
    
    def __init__(self):
        self.total_score = 0
        self.episode_results = []
    
    def evaluate_episode(self, episode_data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single episode"""
        score = 0
        feedback = []
        
        # Success criteria
        if episode_data.get('success', False):
            score += 100
            feedback.append("✓ Successfully completed all tasks")
        else:
            score += 0
            feedback.append("✗ Failed to complete all tasks")
        
        # Efficiency score
        steps = episode_data.get('steps', float('inf'))
        max_steps = episode_data.get('max_steps', 100)
        if steps <= max_steps:
            efficiency = 1.0 - (steps / max_steps)
            efficiency_score = efficiency * 50
            score += efficiency_score
            feedback.append(f"✓ Efficiency score: {efficiency_score:.2f}/50")
        else:
            feedback.append("✗ Exceeded maximum steps")
        
        # Collection metrics
        targets_collected = episode_data.get('targets_collected', 0)
        total_targets = episode_data.get('total_targets', 3)
        target_score = (targets_collected / total_targets) * 30
        score += target_score
        feedback.append(f"✓ Collected {targets_collected}/{total_targets} targets: +{target_score:.2f}")
        
        # Key collection bonus
        keys_collected = episode_data.get('keys_collected', 0)
        key_bonus = keys_collected * 5
        score += key_bonus
        if keys_collected > 0:
            feedback.append(f"✓ Collected {keys_collected} keys: +{key_bonus}")
        
        # Penalty for collisions
        collisions = episode_data.get('collisions', 0)
        collision_penalty = min(collisions * 2, 20)
        score -= collision_penalty
        if collisions > 0:
            feedback.append(f"✗ {collisions} collisions: -{collision_penalty}")
        
        # Final grade
        grade = self._calculate_grade(score)
        
        evaluation = {
            'score': score,
            'grade': grade,
            'feedback': feedback,
            'metrics': {
                'success': episode_data.get('success', False),
                'steps': steps,
                'targets_collected': targets_collected,
                'keys_collected': keys_collected,
                'collisions': collisions,
                'final_reward': episode_data.get('total_reward', 0)
            }
        }
        
        self.episode_results.append(evaluation)
        self.total_score += score
        
        return evaluation
    
    def _calculate_grade(self, score: float) -> str:
        """Calculate letter grade from score"""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'
    
    def get_final_report(self) -> Dict[str, Any]:
        """Generate final evaluation report"""
        if not self.episode_results:
            return {'error': 'No episodes evaluated'}
        
        avg_score = self.total_score / len(self.episode_results)
        success_rate = sum(1 for e in self.episode_results 
                          if e['metrics']['success']) / len(self.episode_results)
        
        return {
            'total_episodes': len(self.episode_results),
            'average_score': avg_score,
            'final_grade': self._calculate_grade(avg_score),
            'success_rate': success_rate,
            'episode_results': self.episode_results
        }
    
    def save_report(self, filename: Optional[str] = None) -> str:
        """Save evaluation report to file"""
        if filename is None:
            filename = f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        report = self.get_final_report()
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        return filename
    
    def reset(self):
        """Reset grading system"""
        self.total_score = 0
        self.episode_results = []