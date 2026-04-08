import numpy as np
import json
import time
from typing import Dict, List, Any, Tuple
from pathlib import Path
import pandas as pd

from env.triage_env import TriageEnv, TriageConfig
from agents.random_agent import RandomAgent, RandomAgentWithBias
from agents.rule_based_agent import RuleBasedAgent
from agents.llm_agent import LLMAgent


class BenchmarkRunner:
    """
    Runs comprehensive benchmarks of triage agents across multiple scenarios.
    """
    
    def __init__(self, 
                 config: TriageConfig = None,
                 output_dir: str = "benchmark_results",
                 seed: int = None):
        """
        Initialize benchmark runner.
        
        Args:
            config: Environment configuration
            output_dir: Directory to save results
            seed: Random seed for reproducibility
        """
        self.config = config if config else TriageConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.seed = seed
        
        # Initialize agents
        self.agents = self._initialize_agents()
        
        # Scenario seeds (0-9 as specified)
        self.scenario_seeds = list(range(10))
        
        # Results storage
        self.results = []
    
    def _initialize_agents(self) -> Dict[str, Any]:
        """Initialize all agents for benchmarking."""
        env = TriageEnv(self.config)
        
        agents = {
            "random": RandomAgent(env.action_space, seed=self.seed),
            "random_biased": RandomAgentWithBias(env.action_space, seed=self.seed),
            "rule_based": RuleBasedAgent(env.action_space, seed=self.seed)
        }
        
        # Only add LLM agent if API key is available
        import os
        if os.getenv("OPENAI_API_KEY"):
            try:
                agents["llm"] = LLMAgent(
                    env.action_space, 
                    model_name="gpt-4o",
                    seed=self.seed
                )
            except Exception as e:
                print(f"Warning: Could not initialize LLM agent: {e}")
        
        return agents
    
    def run_single_episode(self, 
                          agent_name: str, 
                          agent: Any, 
                          scenario_seed: int,
                          episode_num: int) -> Dict[str, Any]:
        """
        Run a single episode for benchmarking.
        
        Args:
            agent_name: Name of the agent
            agent: Agent instance
            scenario_seed: Scenario seed (0-9)
            episode_num: Episode number for this scenario
            
        Returns:
            Episode results dictionary
        """
        # Create environment with scenario seed
        env_config = TriageConfig(seed=self.seed + scenario_seed * 1000 + episode_num)
        env = TriageEnv(env_config)
        
        # Reset environment
        obs, info = env.reset()
        
        # Episode tracking
        episode_data = {
            "agent_name": agent_name,
            "scenario_seed": scenario_seed,
            "episode_num": episode_num,
            "total_reward": 0.0,
            "total_timesteps": 0,
            "n_deaths": 0,
            "n_critical_missed": 0,
            "total_patients": 0,
            "mean_wait_esi1": [],
            "mean_wait_esi2": [],
            "resource_utilization": {
                "beds": [],
                "icu": [],
                "ventilators": []
            },
            "actions_taken": [],
            "final_patients": []
        }
        
        # Track initial patients
        initial_patients = [p for p in env.patients if p is not None]
        episode_data["total_patients"] = len(initial_patients)
        
        # Track ESI-1 and ESI-2 wait times
        esi1_wait_times = []
        esi2_wait_times = []
        
        timestep = 0
        while True:
            # Get agent action
            action = agent.select_action(obs)
            episode_data["actions_taken"].append(action.tolist())
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Update episode data
            episode_data["total_reward"] += reward
            episode_data["total_timesteps"] += 1
            
            # Track resource utilization
            resources = info["resources"]
            episode_data["resource_utilization"]["beds"].append(
                resources["beds_used"] / self.config.n_beds
            )
            episode_data["resource_utilization"]["icu"].append(
                resources["icu_beds_used"] / self.config.n_icu_beds
            )
            episode_data["resource_utilization"]["ventilators"].append(
                resources["ventilators_used"] / self.config.n_ventilators
            )
            
            # Track wait times for ESI-1 and ESI-2 patients
            for patient in env.patients:
                if patient is not None:
                    if patient.esi_level == 1 and patient.status == "waiting":
                        esi1_wait_times.append(patient.time_in_queue)
                    elif patient.esi_level == 2 and patient.status == "waiting":
                        esi2_wait_times.append(patient.time_in_queue)
            
            timestep += 1
            
            # Check termination
            if terminated or truncated:
                break
        
        # Final statistics
        episode_stats = info["episode_stats"]
        episode_data["n_deaths"] = episode_stats["deaths"]
        episode_data["n_critical_missed"] = episode_stats["critical_missed"]
        
        # Calculate mean wait times
        if esi1_wait_times:
            episode_data["mean_wait_esi1"] = np.mean(esi1_wait_times)
        if esi2_wait_times:
            episode_data["mean_wait_esi2"] = np.mean(esi2_wait_times)
        
        # Final patient states
        for patient in env.patients:
            if patient is not None:
                episode_data["final_patients"].append({
                    "id": patient.id,
                    "esi_level": patient.esi_level,
                    "status": patient.status,
                    "time_in_queue": patient.time_in_queue
                })
        
        # Reset agent for next episode
        if hasattr(agent, 'reset_episode'):
            agent.reset_episode()
        
        return episode_data
    
    def run_benchmark(self, 
                      n_runs_per_scenario: int = 3,
                      agents_to_test: List[str] = None) -> List[Dict[str, Any]]:
        """
        Run full benchmark suite.
        
        Args:
            n_runs_per_scenario: Number of runs per scenario
            agents_to_test: List of agent names to test (default: all)
            
        Returns:
            List of episode results
        """
        if agents_to_test is None:
            agents_to_test = list(self.agents.keys())
        
        total_episodes = len(self.scenario_seeds) * n_runs_per_scenario * len(agents_to_test)
        print(f"Starting benchmark: {total_episodes} episodes total")
        
        start_time = time.time()
        
        for scenario_seed in self.scenario_seeds:
            print(f"\nTesting scenario {scenario_seed}...")
            
            for agent_name in agents_to_test:
                if agent_name not in self.agents:
                    print(f"Warning: Agent {agent_name} not available, skipping")
                    continue
                
                agent = self.agents[agent_name]
                print(f"  Running {agent_name} agent...")
                
                for episode_num in range(n_runs_per_scenario):
                    print(f"    Episode {episode_num + 1}/{n_runs_per_scenario}")
                    
                    episode_result = self.run_single_episode(
                        agent_name, agent, scenario_seed, episode_num
                    )
                    
                    self.results.append(episode_result)
        
        end_time = time.time()
        print(f"\nBenchmark completed in {end_time - start_time:.1f} seconds")
        
        # Save results
        self._save_results()
        
        return self.results
    
    def _save_results(self):
        """Save benchmark results to files."""
        timestamp = int(time.time())
        
        # Save detailed results as JSON
        results_file = self.output_dir / f"benchmark_results_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Create summary dataframe
        summary_data = []
        for result in self.results:
            summary_data.append({
                "agent_name": result["agent_name"],
                "scenario_seed": result["scenario_seed"],
                "episode_num": result["episode_num"],
                "total_reward": result["total_reward"],
                "total_timesteps": result["total_timesteps"],
                "n_deaths": result["n_deaths"],
                "n_critical_missed": result["n_critical_missed"],
                "total_patients": result["total_patients"],
                "mean_wait_esi1": result.get("mean_wait_esi1", np.nan),
                "mean_wait_esi2": result.get("mean_wait_esi2", np.nan),
                "avg_bed_utilization": np.mean(result["resource_utilization"]["beds"]) if result["resource_utilization"]["beds"] else 0,
                "avg_icu_utilization": np.mean(result["resource_utilization"]["icu"]) if result["resource_utilization"]["icu"] else 0,
                "avg_vent_utilization": np.mean(result["resource_utilization"]["ventilators"]) if result["resource_utilization"]["ventilators"] else 0
            })
        
        df = pd.DataFrame(summary_data)
        summary_file = self.output_dir / f"benchmark_summary_{timestamp}.csv"
        df.to_csv(summary_file, index=False)
        
        print(f"Results saved to {results_file}")
        print(f"Summary saved to {summary_file}")
    
    def get_agent_summary(self, agent_name: str) -> Dict[str, Any]:
        """Get summary statistics for a specific agent."""
        agent_results = [r for r in self.results if r["agent_name"] == agent_name]
        
        if not agent_results:
            return {}
        
        summary = {
            "agent_name": agent_name,
            "total_episodes": len(agent_results),
            "mean_reward": np.mean([r["total_reward"] for r in agent_results]),
            "std_reward": np.std([r["total_reward"] for r in agent_results]),
            "mean_deaths": np.mean([r["n_deaths"] for r in agent_results]),
            "mean_critical_missed": np.mean([r["n_critical_missed"] for r in agent_results]),
            "mean_wait_esi1": np.nanmean([r.get("mean_wait_esi1", np.nan) for r in agent_results]),
            "mean_wait_esi2": np.nanmean([r.get("mean_wait_esi2", np.nan) for r in agent_results]),
            "mean_bed_utilization": np.mean([
                np.mean(r["resource_utilization"]["beds"]) if r["resource_utilization"]["beds"] else 0 
                for r in agent_results
            ]),
            "mean_icu_utilization": np.mean([
                np.mean(r["resource_utilization"]["icu"]) if r["resource_utilization"]["icu"] else 0 
                for r in agent_results
            ]),
            "mean_vent_utilization": np.mean([
                np.mean(r["resource_utilization"]["ventilators"]) if r["resource_utilization"]["ventilators"] else 0 
                for r in agent_results
            ])
        }
        
        return summary
    
    def compare_agents(self) -> pd.DataFrame:
        """Compare all agents side by side."""
        summaries = []
        
        for agent_name in self.agents.keys():
            summary = self.get_agent_summary(agent_name)
            if summary:
                summaries.append(summary)
        
        return pd.DataFrame(summaries)


def run_benchmark(config: TriageConfig = None,
                 output_dir: str = "benchmark_results",
                 n_runs_per_scenario: int = 3,
                 agents_to_test: List[str] = None,
                 seed: int = 42) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """
    Run benchmark suite with default parameters.
    
    Args:
        config: Environment configuration
        output_dir: Output directory for results
        n_runs_per_scenario: Number of runs per scenario
        agents_to_test: List of agent names to test
        seed: Random seed
        
    Returns:
        Tuple of (detailed_results, summary_dataframe)
    """
    runner = BenchmarkRunner(config, output_dir, seed)
    results = runner.run_benchmark(n_runs_per_scenario, agents_to_test)
    comparison = runner.compare_agents()
    
    return results, comparison


if __name__ == "__main__":
    # Run benchmark with default settings
    results, comparison = run_benchmark()
    
    print("\nBenchmark Results Summary:")
    print(comparison.to_string())
    
    # Save comparison
    comparison.to_csv("benchmark_results/agent_comparison.csv", index=False)
