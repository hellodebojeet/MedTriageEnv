"""
Repository pattern implementation for MedTriage API.
Follows backend-patterns skill recommendations for data access layer.
"""
import numpy as np
from typing import Dict, List, Any, Optional
from env.triage_env import TriageEnv
import logging

logger = logging.getLogger(__name__)

class EnvironmentRepository:
    """Repository for managing TriageEnv environments."""
    
    def __init__(self):
        self.environments: Dict[str, TriageEnv] = {}
        self.agents: Dict[str, Any] = {}  # session_id -> agent
    
    def create_environment(self, session_id: str, config: Any) -> TriageEnv:
        """Create a new environment for the session."""
        env = TriageEnv(config)
        self.environments[session_id] = env
        logger.info(f"Created environment for session: {session_id}")
        return env
    
    def get_environment(self, session_id: str) -> Optional[TriageEnv]:
        """Get environment by session ID."""
        return self.environments.get(session_id)
    
    def delete_environment(self, session_id: str) -> bool:
        """Delete environment by session ID."""
        if session_id in self.environments:
            del self.environments[session_id]
            # Also remove any associated agent
            if session_id in self.agents:
                del self.agents[session_id]
            logger.info(f"Deleted environment for session: {session_id}")
            return True
        return False
    
    def list_environments(self) -> List[str]:
        """List all active session IDs."""
        return list(self.environments.keys())
    
    def store_agent(self, session_id: str, agent: Any) -> None:
        """Store an agent for a session."""
        self.agents[session_id] = agent
        logger.info(f"Stored agent for session: {session_id}")
    
    def get_agent(self, session_id: str) -> Optional[Any]:
        """Get agent by session ID."""
        return self.agents.get(session_id)
    
    def remove_agent(self, session_id: str) -> bool:
        """Remove agent for a session."""
        if session_id in self.agents:
            del self.agents[session_id]
            logger.info(f"Removed agent for session: {session_id}")
            return True
        return False

# Global repository instance
environment_repository = EnvironmentRepository()
