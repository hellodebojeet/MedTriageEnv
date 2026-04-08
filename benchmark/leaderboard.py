import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
import json
from pathlib import Path


def calculate_medtriage_score(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Calculate MedTriage Score (MTS) for benchmark results.
    
    MTS = 0.4 * safety_score + 0.3 * efficiency_score
        + 0.2 * resource_score + 0.1 * throughput_score
    
    Args:
        results: List of episode results for an agent
        
    Returns:
        Dictionary with MTS and component scores
    """
    if not results:
        return {"mts": 0.0, "safety": 0.0, "efficiency": 0.0, "resource": 0.0, "throughput": 0.0}
    
    # Calculate safety score
    total_critical_patients = sum(r.get("total_critical_patients", 0) for r in results)
    total_deaths = sum(r.get("n_deaths", 0) for r in results)
    total_critical_missed = sum(r.get("n_critical_missed", 0) for r in results)
    
    if total_critical_patients > 0:
        safety_score = 1.0 - (total_deaths + total_critical_missed) / total_critical_patients
    else:
        safety_score = 1.0  # Perfect if no critical patients
    
    # Calculate efficiency score
    mean_wait_esi1 = np.nanmean([r.get("mean_wait_esi1", np.nan) for r in results])
    mean_wait_esi2 = np.nanmean([r.get("mean_wait_esi2", np.nan) for r in results])
    mean_reward = np.mean([r.get("total_reward", 0) for r in results])
    
    # Normalize wait times (lower is better, target < 15 min for ESI-1, < 30 min for ESI-2)
    wait_score_esi1 = max(0, 1.0 - mean_wait_esi1 / 15.0) if not np.isnan(mean_wait_esi1) else 0.5
    wait_score_esi2 = max(0, 1.0 - mean_wait_esi2 / 30.0) if not np.isnan(mean_wait_esi2) else 0.5
    
    # Normalize reward (assuming -100 to +100 range)
    reward_score = (mean_reward + 100) / 200.0
    reward_score = max(0, min(1, reward_score))
    
    efficiency_score = (wait_score_esi1 + wait_score_esi2 + reward_score) / 3.0
    
    # Calculate resource score
    bed_utilizations = []
    icu_utilizations = []
    vent_utilizations = []
    
    for r in results:
        if r["resource_utilization"]["beds"]:
            bed_utilizations.append(np.mean(r["resource_utilization"]["beds"]))
        if r["resource_utilization"]["icu"]:
            icu_utilizations.append(np.mean(r["resource_utilization"]["icu"]))
        if r["resource_utilization"]["ventilators"]:
            vent_utilizations.append(np.mean(r["resource_utilization"]["ventilators"]))
    
    # Good resource utilization is balanced (not too high, not too low)
    # Target: 60-80% utilization for beds, 40-60% for ICU/vents
    bed_score = 1.0 - abs(np.mean(bed_utilizations) - 0.7) if bed_utilizations else 0.5
    icu_score = 1.0 - abs(np.mean(icu_utilizations) - 0.5) if icu_utilizations else 0.5
    vent_score = 1.0 - abs(np.mean(vent_utilizations) - 0.5) if vent_utilizations else 0.5
    
    resource_score = (bed_score + icu_score + vent_score) / 3.0
    
    # Calculate throughput score
    total_patients_processed = sum(r.get("total_patients", 0) for r in results)
    total_timesteps = sum(r.get("total_timesteps", 1) for r in results)
    
    # Patients per timestep (higher is better)
    throughput = total_patients_processed / max(1, total_timesteps)
    throughput_score = min(1.0, throughput / 0.5)  # Normalize assuming 0.5 patients/timestep is excellent
    
    # Calculate final MTS
    mts = (0.4 * safety_score + 
            0.3 * efficiency_score + 
            0.2 * resource_score + 
            0.1 * throughput_score)
    
    return {
        "mts": mts,
        "safety": safety_score,
        "efficiency": efficiency_score,
        "resource": resource_score,
        "throughput": throughput_score,
        "mean_wait_esi1": mean_wait_esi1,
        "mean_wait_esi2": mean_wait_esi2,
        "mean_reward": mean_reward,
        "total_deaths": total_deaths,
        "total_critical_missed": total_critical_missed,
        "bed_utilization": np.mean(bed_utilizations) if bed_utilizations else 0,
        "icu_utilization": np.mean(icu_utilizations) if icu_utilizations else 0,
        "vent_utilization": np.mean(vent_utilizations) if vent_utilizations else 0
    }


class Leaderboard:
    """
    Manages and displays benchmark leaderboard with MedTriage Score rankings.
    """
    
    def __init__(self, results_file: str = None):
        """
        Initialize leaderboard.
        
        Args:
            results_file: Path to benchmark results JSON file
        """
        self.results_file = results_file
        self.results = []
        self.agent_scores = {}
        
        if results_file and Path(results_file).exists():
            self.load_results(results_file)
    
    def load_results(self, results_file: str):
        """Load benchmark results from JSON file."""
        with open(results_file, 'r') as f:
            self.results = json.load(f)
        
        self.calculate_all_scores()
    
    def add_results(self, results: List[Dict[str, Any]]):
        """Add new results and recalculate scores."""
        self.results.extend(results)
        self.calculate_all_scores()
    
    def calculate_all_scores(self):
        """Calculate MTS scores for all agents."""
        # Group results by agent
        agent_results = {}
        for result in self.results:
            agent_name = result["agent_name"]
            if agent_name not in agent_results:
                agent_results[agent_name] = []
            agent_results[agent_name].append(result)
        
        # Calculate scores for each agent
        for agent_name, agent_result_list in agent_results.items():
            self.agent_scores[agent_name] = calculate_medtriage_score(agent_result_list)
    
    def get_ranking(self) -> pd.DataFrame:
        """Get ranked leaderboard as DataFrame."""
        ranking_data = []
        
        for agent_name, scores in self.agent_scores.items():
            ranking_data.append({
                "Rank": 0,  # Will be filled after sorting
                "Agent": agent_name,
                "MTS": scores["mts"],
                "Safety": scores["safety"],
                "Efficiency": scores["efficiency"],
                "Resource": scores["resource"],
                "Throughput": scores["throughput"],
                "Mean Reward": scores["mean_reward"],
                "ESI-1 Wait": scores.get("mean_wait_esi1", 0),
                "ESI-2 Wait": scores.get("mean_wait_esi2", 0),
                "Deaths": scores["total_deaths"],
                "Critical Missed": scores["total_critical_missed"],
                "Bed Util": scores["bed_utilization"],
                "ICU Util": scores["icu_utilization"],
                "Vent Util": scores["vent_utilization"]
            })
        
        df = pd.DataFrame(ranking_data)
        
        # Sort by MTS score
        df = df.sort_values("MTS", ascending=False).reset_index(drop=True)
        df["Rank"] = range(1, len(df) + 1)
        
        return df
    
    def print_leaderboard(self):
        """Print formatted leaderboard table."""
        df = self.get_ranking()
        
        print("\n" + "="*120)
        print("MEDTRIAGE ENVIRONMENT LEADERBOARD")
        print("="*120)
        print(f"{'Rank':<4} {'Agent':<15} {'MTS':<6} {'Safety':<7} {'Efficiency':<11} {'Resource':<9} "
              f"{'Throughput':<11} {'Reward':<8} {'ESI-1 Wait':<11} {'ESI-2 Wait':<11} {'Deaths':<7}")
        print("-"*120)
        
        for _, row in df.iterrows():
            print(f"{row['Rank']:<4} {row['Agent']:<15} {row['MTS']:<6.3f} {row['Safety']:<7.3f} "
                  f"{row['Efficiency']:<11.3f} {row['Resource']:<9.3f} {row['Throughput']:<11.3f} "
                  f"{row['Mean Reward']:<8.1f} {row['ESI-1 Wait']:<11.1f} {row['ESI-2 Wait']:<11.1f} "
                  f"{row['Deaths']:<7}")
        
        print("="*120)
    
    def print_detailed_breakdown(self, agent_name: str = None):
        """Print detailed breakdown for specific agent or all agents."""
        if agent_name:
            agents = [agent_name] if agent_name in self.agent_scores else []
        else:
            agents = list(self.agent_scores.keys())
        
        for agent in agents:
            scores = self.agent_scores[agent]
            print(f"\n{'='*60}")
            print(f"DETAILED BREAKDOWN: {agent.upper()}")
            print(f"{'='*60}")
            print(f"Overall MedTriage Score (MTS): {scores['mts']:.3f}")
            print(f"\nComponent Scores:")
            print(f"  Safety (40%):      {scores['safety']:.3f}")
            print(f"  Efficiency (30%):  {scores['efficiency']:.3f}")
            print(f"  Resource (20%):    {scores['resource']:.3f}")
            print(f"  Throughput (10%):  {scores['throughput']:.3f}")
            
            print(f"\nKey Metrics:")
            print(f"  Mean Episode Reward:     {scores['mean_reward']:.1f}")
            print(f"  Mean ESI-1 Wait Time:   {scores.get('mean_wait_esi1', 0):.1f} min")
            print(f"  Mean ESI-2 Wait Time:   {scores.get('mean_wait_esi2', 0):.1f} min")
            print(f"  Total Deaths:           {scores['total_deaths']}")
            print(f"  Critical Patients Missed: {scores['total_critical_missed']}")
            
            print(f"\nResource Utilization:")
            print(f"  Beds:      {scores['bed_utilization']:.1%}")
            print(f"  ICU:       {scores['icu_utilization']:.1%}")
            print(f"  Vents:     {scores['vent_utilization']:.1%}")
    
    def save_leaderboard(self, filename: str):
        """Save leaderboard to CSV file."""
        df = self.get_ranking()
        df.to_csv(filename, index=False)
        print(f"Leaderboard saved to {filename}")
    
    def get_agent_comparison(self, agent1: str, agent2: str) -> Dict[str, Any]:
        """Compare two agents side by side."""
        if agent1 not in self.agent_scores or agent2 not in self.agent_scores:
            return {}
        
        scores1 = self.agent_scores[agent1]
        scores2 = self.agent_scores[agent2]
        
        comparison = {
            "agent1": agent1,
            "agent2": agent2,
            "mts_diff": scores1["mts"] - scores2["mts"],
            "safety_diff": scores1["safety"] - scores2["safety"],
            "efficiency_diff": scores1["efficiency"] - scores2["efficiency"],
            "resource_diff": scores1["resource"] - scores2["resource"],
            "throughput_diff": scores1["throughput"] - scores2["throughput"],
            "reward_diff": scores1["mean_reward"] - scores2["mean_reward"],
            "wait_esi1_diff": scores1.get("mean_wait_esi1", 0) - scores2.get("mean_wait_esi1", 0),
            "wait_esi2_diff": scores1.get("mean_wait_esi2", 0) - scores2.get("mean_wait_esi2", 0),
            "deaths_diff": scores1["total_deaths"] - scores2["total_deaths"],
            "critical_missed_diff": scores1["total_critical_missed"] - scores2["total_critical_missed"]
        }
        
        return comparison
    
    def print_agent_comparison(self, agent1: str, agent2: str):
        """Print detailed comparison between two agents."""
        comparison = self.get_agent_comparison(agent1, agent2)
        
        if not comparison:
            print(f"Cannot compare {agent1} and {agent2} - one or both agents not found")
            return
        
        print(f"\n{'='*80}")
        print(f"AGENT COMPARISON: {agent1.upper()} vs {agent2.upper()}")
        print(f"{'='*80}")
        
        print(f"Overall MTS Difference: {comparison['mts_diff']:+.3f}")
        print(f"  ({agent1} {'wins' if comparison['mts_diff'] > 0 else 'loses'})")
        print()
        
        print("Component Score Differences:")
        print(f"  Safety:      {comparison['safety_diff']:+.3f}")
        print(f"  Efficiency:  {comparison['efficiency_diff']:+.3f}")
        print(f"  Resource:    {comparison['resource_diff']:+.3f}")
        print(f"  Throughput:  {comparison['throughput_diff']:+.3f}")
        print()
        
        print("Key Metric Differences:")
        print(f"  Mean Reward:     {comparison['reward_diff']:+.1f}")
        print(f"  ESI-1 Wait:     {comparison['wait_esi1_diff']:+.1f} min")
        print(f"  ESI-2 Wait:     {comparison['wait_esi2_diff']:+.1f} min")
        print(f"  Deaths:          {comparison['deaths_diff']:+d}")
        print(f"  Critical Missed:  {comparison['critical_missed_diff']:+d}")


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        results_file = sys.argv[1]
        leaderboard = Leaderboard(results_file)
    else:
        print("Usage: python leaderboard.py <results_file.json>")
        sys.exit(1)
    
    leaderboard.print_leaderboard()
    leaderboard.print_detailed_breakdown()
    leaderboard.save_leaderboard("leaderboard.csv")
