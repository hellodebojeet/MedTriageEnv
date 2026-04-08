"""
MedTriageEnv: AI-Driven Emergency Room Triage Environment

A reinforcement learning environment for training and evaluating AI agents 
in emergency department triage scenarios.
"""

__version__ = "1.0.0"
__author__ = "MedTriage Team"

from .env import TriageEnv, Patient, TriageConfig
from .agents import RandomAgent, RuleBasedAgent, LLMAgent
from .data import SyntheticPatientGenerator, MIMICLoader
from .benchmark import run_benchmark, Leaderboard
from .api import app as api_app
from .dashboard import TriageDashboard

__all__ = [
    # Core environment
    "TriageEnv",
    "Patient", 
    "TriageConfig",
    
    # Agents
    "RandomAgent",
    "RuleBasedAgent",
    "LLMAgent",
    
    # Data
    "SyntheticPatientGenerator",
    "MIMICLoader",
    
    # Benchmarking
    "run_benchmark",
    "Leaderboard",
    
    # API and Dashboard
    "api_app",
    "TriageDashboard"
]
