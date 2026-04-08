#!/usr/bin/env python3
"""
Simplified MedTriage API server that handles imports directly.
"""

import sys
import os
from pathlib import Path

# Add current directory to Python path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

# Set environment variables
os.environ['MEDTRIAGE_API_KEY'] = 'dev-key'

from fastapi import FastAPI, HTTPException, Depends, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Any, Optional
import numpy as np
import uvicorn
import json

# Import directly from modules
from env.triage_env import TriageEnv, TriageConfig
from agents.random_agent import RandomAgent
from agents.rule_based_agent import RuleBasedAgent
from agents.llm_agent import LLMAgent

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
API_KEY = os.getenv("MEDTRIAGE_API_KEY", "dev-key")

def verify_api_key(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verify API key for authentication."""
    if credentials.credentials != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials

# Create FastAPI app
app = FastAPI(
    title="MedTriage Environment API",
    description="REST API for AI-driven emergency room triage simulation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Environment and agents storage
environments = {}  # session_id -> environment
agents = {}  # session_id -> agent
current_config = TriageConfig()

def convert_observation(obs: Dict[str, Any]) -> Dict[str, Any]:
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

@app.post("/env/reset", response_model=ResetResponse)
async def reset_environment(
    config: Optional[ConfigRequest] = None,
    session_id: str = "default",
    api_key: str = Depends(verify_api_key)
):
    """Reset the environment to initial state."""
    try:
        # Update config if provided
        if config:
            current_config.__dict__.update(config.__dict__)
        
        # Create new environment
        env = TriageEnv(current_config)
        obs, info = env.reset()
        
        # Store environment
        environments[session_id] = env
        
        # Convert observation to JSON-serializable format
        obs_dict = convert_observation(obs)
        
        return ResetResponse(
            observation=obs_dict,
            info=info
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "MedTriage API"}

if __name__ == "__main__":
    print("Starting MedTriage API server...")
    print("API Key: dev-key")
    print("Server will be available at: http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)
