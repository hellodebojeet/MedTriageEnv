from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
import numpy as np
import uvicorn
import os
import json
from pathlib import Path

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.triage_env import TriageEnv, TriageConfig
from agents.random_agent import RandomAgent
from agents.rule_based_agent import RuleBasedAgent
from agents.llm_agent import LLMAgent
from benchmark.run_benchmark import run_benchmark
from benchmark.leaderboard import Leaderboard


# Pydantic models for API
class ActionRequest(BaseModel):
    actions: List[int]


class ConfigRequest(BaseModel):
    n_beds: int = 8
    n_icu_beds: int = 2
    n_ventilators: int = 2
    max_patients_in_queue: int = 12
    sim_duration_minutes: int = 480
    timestep_minutes: int = 5
    missingness_rate: float = 0.25
    n_initial_patients: int = 8
    arrival_rate: float = 1.2
    seed: Optional[int] = None


class AgentConfig(BaseModel):
    agent_type: str  # "random", "rule_based", "llm"
    model_name: Optional[str] = "gpt-4o"
    api_key: Optional[str] = None


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    info: Dict[str, Any]


class ResetResponse(BaseModel):
    observation: Dict[str, Any]
    info: Dict[str, Any]


# Security
security = HTTPBearer()
API_KEY = os.getenv("MEDTRIAGE_API_KEY", "your-api-key-here")


def verify_api_key(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verify API key for authentication."""
    if credentials.credentials != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


class TriageAPIServer:
    """Main API server for MedTriage environment."""
    
    def __init__(self):
        """Initialize the API server."""
        self.app = FastAPI(
            title="MedTriage Environment API",
            description="REST API for AI-driven emergency room triage simulation",
            version="1.0.0"
        )
        
        # Add CORS middleware
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Environment and agents storage
        self.environments = {}  # session_id -> environment
        self.agents = {}  # session_id -> agent
        self.current_config = TriageConfig()
        
        # Setup routes
        self._setup_routes()
    
    def _setup_routes(self):
        """Setup API routes."""
        
        @self.app.post("/env/reset", response_model=ResetResponse)
        async def reset_environment(
            config: Optional[ConfigRequest] = None,
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Reset the environment to initial state."""
            try:
                # Update config if provided
                if config:
                    self.current_config = TriageConfig(
                        n_beds=config.n_beds,
                        n_icu_beds=config.n_icu_beds,
                        n_ventilators=config.n_ventilators,
                        max_patients_in_queue=config.max_patients_in_queue,
                        sim_duration_minutes=config.sim_duration_minutes,
                        timestep_minutes=config.timestep_minutes,
                        missingness_rate=config.missingness_rate,
                        n_initial_patients=config.n_initial_patients,
                        arrival_rate=config.arrival_rate,
                        seed=config.seed
                    )
                
                # Create new environment
                env = TriageEnv(self.current_config)
                obs, info = env.reset()
                
                # Store environment
                self.environments[session_id] = env
                
                # Convert observation to JSON-serializable format
                obs_dict = self._convert_observation(obs)
                
                return ResetResponse(
                    observation=obs_dict,
                    info=info
                )
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/env/step", response_model=StepResponse)
        async def step_environment(
            action_request: ActionRequest,
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Execute one timestep in the environment."""
            try:
                if session_id not in self.environments:
                    raise HTTPException(
                        status_code=404, 
                        detail="Environment not found. Call /env/reset first."
                    )
                
                env = self.environments[session_id]
                action = np.array(action_request.actions)
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Convert observation to JSON-serializable format
                obs_dict = self._convert_observation(obs)
                
                return StepResponse(
                    observation=obs_dict,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info=info
                )
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/env/state")
        async def get_environment_state(
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Get current environment state as JSON."""
            try:
                if session_id not in self.environments:
                    raise HTTPException(
                        status_code=404, 
                        detail="Environment not found. Call /env/reset first."
                    )
                
                env = self.environments[session_id]
                obs = env._get_observation()
                patient_summary = env.get_patient_summary()
                
                return {
                    "observation": self._convert_observation(obs),
                    "patient_summary": patient_summary,
                    "resources": env.resources.copy(),
                    "current_timestep": env.current_timestep,
                    "sim_time": env.sim_time,
                    "episode_stats": env.episode_stats.copy()
                }
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/env/render")
        async def render_environment(
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Get ASCII table of current ER state."""
            try:
                if session_id not in self.environments:
                    raise HTTPException(
                        status_code=404, 
                        detail="Environment not found. Call /env/reset first."
                    )
                
                env = self.environments[session_id]
                
                # Capture render output
                import io
                import sys
                old_stdout = sys.stdout
                sys.stdout = buffer = io.StringIO()
                
                env.render(mode="human")
                
                sys.stdout = old_stdout
                render_output = buffer.getvalue()
                
                return {"render": render_output}
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/env/seed/{seed}")
        async def set_environment_seed(
            seed: int,
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Reset environment with specific scenario seed."""
            try:
                config = ConfigRequest(seed=seed)
                return await reset_environment(config, session_id, api_key)
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/agent/load")
        async def load_agent(
            agent_config: AgentConfig,
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Load an agent for the given session."""
            try:
                if session_id not in self.environments:
                    raise HTTPException(
                        status_code=404, 
                        detail="Environment not found. Call /env/reset first."
                    )
                
                env = self.environments[session_id]
                
                # Create agent based on type
                if agent_config.agent_type == "random":
                    agent = RandomAgent(env.action_space)
                elif agent_config.agent_type == "rule_based":
                    agent = RuleBasedAgent(env.action_space)
                elif agent_config.agent_type == "llm":
                    if not agent_config.api_key and not os.getenv("OPENAI_API_KEY"):
                        raise HTTPException(
                            status_code=400,
                            detail="OpenAI API key required for LLM agent"
                        )
                    agent = LLMAgent(
                        env.action_space,
                        model_name=agent_config.model_name or "gpt-4o",
                        api_key=agent_config.api_key
                    )
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unknown agent type: {agent_config.agent_type}"
                    )
                
                # Store agent
                self.agents[session_id] = agent
                
                return {
                    "message": f"Loaded {agent_config.agent_type} agent",
                    "agent_type": agent_config.agent_type,
                    "session_id": session_id
                }
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/agent/step")
        async def agent_step(
            session_id: str = "default",
            api_key: str = Depends(verify_api_key)
        ):
            """Execute one step using the loaded agent."""
            try:
                if session_id not in self.environments:
                    raise HTTPException(
                        status_code=404, 
                        detail="Environment not found. Call /env/reset first."
                    )
                
                if session_id not in self.agents:
                    raise HTTPException(
                        status_code=404, 
                        detail="Agent not loaded. Call /agent/load first."
                    )
                
                env = self.environments[session_id]
                agent = self.agents[session_id]
                
                # Get observation and agent action
                obs = env._get_observation()
                action = agent.select_action(obs)
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Convert to JSON
                obs_dict = self._convert_observation(obs)
                
                return StepResponse(
                    observation=obs_dict,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                    info={
                        **info,
                        "agent_action": action.tolist(),
                        "agent_type": type(agent).__name__
                    }
                )
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/benchmark/run")
        async def run_benchmark_endpoint(
            config: Optional[ConfigRequest] = None,
            n_runs: int = 3,
            agents: Optional[List[str]] = None,
            api_key: str = Depends(verify_api_key)
        ):
            """Run benchmark suite and return results."""
            try:
                env_config = None
                if config:
                    env_config = TriageConfig(
                        n_beds=config.n_beds,
                        n_icu_beds=config.n_icu_beds,
                        n_ventilators=config.n_ventilators,
                        max_patients_in_queue=config.max_patients_in_queue,
                        sim_duration_minutes=config.sim_duration_minutes,
                        timestep_minutes=config.timestep_minutes,
                        missingness_rate=config.missingness_rate,
                        n_initial_patients=config.n_initial_patients,
                        arrival_rate=config.arrival_rate,
                        seed=config.seed
                    )
                
                # Run benchmark
                results, comparison = run_benchmark(
                    config=env_config,
                    n_runs_per_scenario=n_runs,
                    agents_to_test=agents
                )
                
                # Convert results to JSON-serializable format
                json_results = []
                for result in results:
                    json_result = result.copy()
                    # Convert numpy arrays to lists
                    if "actions_taken" in json_result:
                        json_result["actions_taken"] = [
                            actions if isinstance(actions, list) else actions.tolist()
                            for actions in json_result["actions_taken"]
                        ]
                    json_results.append(json_result)
                
                return {
                    "results": json_results,
                    "comparison": comparison.to_dict("records"),
                    "summary": {
                        "total_episodes": len(results),
                        "agents_tested": list(comparison["agent_name"].unique()),
                        "best_agent": comparison.iloc[0]["agent_name"] if len(comparison) > 0 else None
                    }
                }
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/leaderboard")
        async def get_leaderboard(
            results_file: Optional[str] = None,
            api_key: str = Depends(verify_api_key)
        ):
            """Get current leaderboard."""
            try:
                # Look for latest results file if not specified
                if not results_file:
                    results_dir = Path("benchmark_results")
                    if results_dir.exists():
                        result_files = list(results_dir.glob("benchmark_results_*.json"))
                        if result_files:
                            results_file = str(max(result_files, key=lambda p: p.stat().st_mtime))
                
                if not results_file or not Path(results_file).exists():
                    return {"message": "No benchmark results found", "leaderboard": []}
                
                # Load and calculate leaderboard
                leaderboard = Leaderboard(results_file)
                ranking = leaderboard.get_ranking()
                
                return {
                    "leaderboard": ranking.to_dict("records"),
                    "results_file": results_file
                }
                
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/health")
        async def health_check():
            """Health check endpoint."""
            return {"status": "healthy", "service": "MedTriage API"}
    
    def _convert_observation(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Convert numpy arrays in observation to JSON-serializable format."""
        converted = {}
        
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                converted[key] = value.tolist()
            elif isinstance(value, np.integer):
                converted[key] = int(value)
            elif isinstance(value, np.floating):
                converted[key] = float(value)
            else:
                converted[key] = value
        
        return converted


# Create global app instance
api_server = TriageAPIServer()
app = api_server.app


def run_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the API server."""
    uvicorn.run(
        "medtriageenv.api.server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    run_server(reload=True)
