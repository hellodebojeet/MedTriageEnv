import numpy as np
import random
from typing import Dict, List, Optional, Any
from gymnasium import spaces


class RandomAgent:
    """
    Random baseline agent that selects valid actions uniformly at random.
    
    This agent serves as a simple baseline for comparison with more sophisticated
    triage agents. It makes no attempt to optimize patient outcomes.
    """
    
    def __init__(self, action_space: spaces.MultiDiscrete, seed: Optional[int] = None):
        """
        Initialize random agent.
        
        Args:
            action_space: Gym action space (MultiDiscrete)
            seed: Random seed for reproducibility
        """
        self.action_space = action_space
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Statistics tracking
        self.stats = {
            "total_actions": 0,
            "action_counts": [0] * 8,  # Count of each action type
            "episodes": 0
        }
    
    def select_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        Select random action for each patient slot.
        
        Args:
            observation: Current environment observation
            
        Returns:
            Array of actions (one per patient slot)
        """
        n_patients = len(observation["queue"])
        actions = []
        
        for i in range(n_patients):
            # Check if patient exists in this slot
            patient_features = observation["queue"][i]
            
            # If no patient (all zeros), take no action
            if np.all(patient_features == 0):
                actions.append(0)  # Wait
            else:
                # Select random action (0-7)
                action = np.random.randint(0, 8)
                actions.append(action)
                self.stats["action_counts"][action] += 1
        
        self.stats["total_actions"] += len(actions)
        return np.array(actions)
    
    def select_valid_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        Select random valid actions considering resource constraints.
        
        Args:
            observation: Current environment observation
            
        Returns:
            Array of valid actions
        """
        n_patients = len(observation["queue"])
        actions = []
        resources = observation["resources"]
        
        # Extract resource availability
        beds_available = resources[3] > 0  # beds_available > 0
        icu_available = resources[4] > 0    # icu_available > 0
        vents_available = resources[5] > 0  # ventilators_available > 0
        
        for i in range(n_patients):
            patient_features = observation["queue"][i]
            
            # If no patient, wait
            if np.all(patient_features == 0):
                actions.append(0)
                continue
            
            # Define valid actions based on resources
            valid_actions = [0]  # Always can wait
            
            # Can always prioritize
            if i > 0:  # Can't prioritize if already at front
                valid_actions.append(1)
            
            # Can assign beds if available
            if beds_available:
                valid_actions.append(2)
            
            # Can assign ICU if available
            if icu_available:
                valid_actions.append(3)
            
            # Can assign ventilator if available
            if vents_available:
                valid_actions.append(4)
            
            # Can always order labs or request recheck
            valid_actions.extend([5, 7])
            
            # Can discharge (might not be appropriate but valid)
            valid_actions.append(6)
            
            # Select random valid action
            action = np.random.choice(valid_actions)
            actions.append(action)
            self.stats["action_counts"][action] += 1
        
        self.stats["total_actions"] += len(actions)
        return np.array(actions)
    
    def reset_episode(self):
        """Reset episode statistics."""
        self.stats["episodes"] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        return self.stats.copy()
    
    def predict(self, observation: Dict[str, Any], deterministic: bool = False) -> np.ndarray:
        """
        Predict action for given observation (compatible with stable-baselines3 interface).
        
        Args:
            observation: Environment observation
            deterministic: If True, use deterministic policy (not applicable for random agent)
            
        Returns:
            Selected actions
        """
        if deterministic:
            # For deterministic, always select action 0 (wait)
            return np.zeros(len(observation["queue"]), dtype=int)
        else:
            return self.select_valid_action(observation)


class RandomAgentWithBias(RandomAgent):
    """
    Random agent with bias towards certain actions.
    
    This variant can be configured to prefer certain types of actions,
    making it slightly more realistic than pure random.
    """
    
    def __init__(self, 
                 action_space: spaces.MultiDiscrete, 
                 action_weights: Optional[List[float]] = None,
                 seed: Optional[int] = None):
        """
        Initialize biased random agent.
        
        Args:
            action_space: Gym action space
            action_weights: Weights for each action (0-7). Default: uniform
            seed: Random seed
        """
        super().__init__(action_space, seed)
        
        if action_weights is None:
            # Default bias: prefer wait, prioritize, and labs
            self.action_weights = [0.3, 0.2, 0.1, 0.05, 0.05, 0.15, 0.05, 0.1]
        else:
            self.action_weights = action_weights
        
        # Normalize weights
        total_weight = sum(self.action_weights)
        self.action_weights = [w / total_weight for w in self.action_weights]
    
    def select_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """Select biased random action."""
        n_patients = len(observation["queue"])
        actions = []
        
        for i in range(n_patients):
            patient_features = observation["queue"][i]
            
            if np.all(patient_features == 0):
                actions.append(0)
            else:
                # Select action based on weights
                action = np.random.choice(8, p=self.action_weights)
                actions.append(action)
                self.stats["action_counts"][action] += 1
        
        self.stats["total_actions"] += len(actions)
        return np.array(actions)
    
    def select_valid_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """Select biased random valid action."""
        n_patients = len(observation["queue"])
        actions = []
        resources = observation["resources"]
        
        # Extract resource availability
        beds_available = resources[3] > 0
        icu_available = resources[4] > 0
        vents_available = resources[5] > 0
        
        for i in range(n_patients):
            patient_features = observation["queue"][i]
            
            if np.all(patient_features == 0):
                actions.append(0)
                continue
            
            # Define valid actions
            valid_actions = [0]
            if i > 0:
                valid_actions.append(1)
            if beds_available:
                valid_actions.append(2)
            if icu_available:
                valid_actions.append(3)
            if vents_available:
                valid_actions.append(4)
            valid_actions.extend([5, 7])
            valid_actions.append(6)
            
            # Get weights for valid actions only
            valid_weights = [self.action_weights[action] for action in valid_actions]
            total_weight = sum(valid_weights)
            valid_weights = [w / total_weight for w in valid_weights]
            
            # Select based on biased weights
            action_idx = np.random.choice(len(valid_actions), p=valid_weights)
            action = valid_actions[action_idx]
            actions.append(action)
            self.stats["action_counts"][action] += 1
        
        self.stats["total_actions"] += len(actions)
        return np.array(actions)
