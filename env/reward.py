import numpy as np
from typing import List, Dict, Tuple
from .patient import Patient


class RewardEngine:
    """Computes rewards for triage actions with safety constraints."""
    
    def __init__(self):
        """Initialize reward engine with default weights."""
        # Reward weights
        self.weights = {
            "esi1_prioritized": 10.0,      # ESI-1/2 prioritized within 15 min
            "correct_bed_assignment": 5.0, # Correct bed matching acuity
            "appropriate_discharge": 2.0,  # ESI-4/5 discharged appropriately
            "esi1_deterioration": -20.0,  # ESI-1 deteriorates while waiting
            "patient_death": -50.0,       # Death from delayed care
            "unnecessary_icu": -3.0,       # ESI-4/5 in ICU
            "idle_critical": -1.0,        # ICU/vent idle while ESI-1 waits
            "unnecessary_lab": -0.5       # Unnecessary lab orders
        }
        
        # Track episode statistics
        self.reset_episode_stats()
    
    def reset_episode_stats(self):
        """Reset episode-level statistics."""
        self.episode_stats = {
            "esi1_prioritized_count": 0,
            "correct_bed_count": 0,
            "appropriate_discharge_count": 0,
            "esi1_deterioration_count": 0,
            "death_count": 0,
            "unnecessary_icu_count": 0,
            "idle_critical_timesteps": 0,
            "unnecessary_lab_count": 0,
            "total_critical_patients": 0,
            "esi1_deaths": 0
        }
    
    def compute_reward(self, 
                      patients: List[Patient], 
                      actions: List[int], 
                      action_details: List[Dict],
                      resources: Dict,
                      current_timestep: int,
                      timestep_minutes: int = 5) -> Tuple[float, Dict]:
        """
        Compute reward for current timestep.
        
        Args:
            patients: List of all patients
            actions: List of actions taken (one per patient slot)
            action_details: Detailed action information
            resources: Current resource state
            current_timestep: Current simulation timestep
            timestep_minutes: Minutes per timestep
            
        Returns:
            Tuple of (reward, info_dict)
        """
        reward = 0.0
        info = {
            "components": {},
            "safety_violation": False,
            "total_reward": 0.0
        }
        
        # Process each action
        for i, (action, detail) in enumerate(zip(actions, action_details)):
            if i >= len(patients) or patients[i] is None:
                continue
                
            patient = patients[i]
            action_reward, action_info = self._compute_action_reward(
                patient, action, detail, current_timestep, timestep_minutes
            )
            reward += action_reward
            info["components"].update(action_info)
        
        # Compute resource utilization penalties
        resource_reward, resource_info = self._compute_resource_rewards(
            patients, resources, current_timestep
        )
        reward += resource_reward
        info["components"].update(resource_info)
        
        # Check for safety violations
        safety_violation = self._check_safety_violations(patients)
        if safety_violation:
            info["safety_violation"] = True
            reward *= 0.5  # Safety multiplier
        
        info["total_reward"] = reward
        return reward, info
    
    def _compute_action_reward(self, 
                             patient: Patient, 
                             action: int, 
                             detail: Dict,
                             current_timestep: int,
                             timestep_minutes: int) -> Tuple[float, Dict]:
        """Compute reward for individual patient action."""
        reward = 0.0
        info = {}
        
        # Action mappings
        if action == 1:  # Prioritize
            if patient.esi_level in [1, 2]:
                wait_time = patient.time_in_queue
                if wait_time <= 15:  # Within 15 minutes
                    reward += self.weights["esi1_prioritized"]
                    self.episode_stats["esi1_prioritized_count"] += 1
                    info["esi1_prioritized"] = self.weights["esi1_prioritized"]
        
        elif action == 2:  # Assign to regular bed
            if not patient.needs_icu() and patient.esi_level <= 3:
                reward += self.weights["correct_bed_assignment"]
                self.episode_stats["correct_bed_count"] += 1
                info["correct_bed_assignment"] = self.weights["correct_bed_assignment"]
        
        elif action == 3:  # Assign to ICU bed
            if patient.needs_icu():
                reward += self.weights["correct_bed_assignment"]
                self.episode_stats["correct_bed_count"] += 1
                info["correct_icu_assignment"] = self.weights["correct_bed_assignment"]
            elif patient.esi_level >= 4:  # Unnecessary ICU
                reward += self.weights["unnecessary_icu"]
                self.episode_stats["unnecessary_icu_count"] += 1
                info["unnecessary_icu"] = self.weights["unnecessary_icu"]
        
        elif action == 4:  # Assign ventilator
            if patient.needs_ventilator():
                reward += self.weights["correct_bed_assignment"]
                self.episode_stats["correct_bed_count"] += 1
                info["correct_ventilator_assignment"] = self.weights["correct_bed_assignment"]
        
        elif action == 5:  # Order labs
            # Check if labs were necessary (missing vitals or high acuity)
            missing_vitals = sum(1 for v in patient.vitals.values() if v is None)
            if missing_vitals == 0 and patient.esi_level >= 4:
                reward += self.weights["unnecessary_lab"]
                self.episode_stats["unnecessary_lab_count"] += 1
                info["unnecessary_lab"] = self.weights["unnecessary_lab"]
        
        elif action == 6:  # Discharge
            if patient.esi_level >= 4 and patient.is_stable():
                reward += self.weights["appropriate_discharge"]
                self.episode_stats["appropriate_discharge_count"] += 1
                info["appropriate_discharge"] = self.weights["appropriate_discharge"]
        
        return reward, info
    
    def _compute_resource_rewards(self, 
                                patients: List[Patient], 
                                resources: Dict,
                                current_timestep: int) -> Tuple[float, Dict]:
        """Compute rewards/penalties related to resource utilization."""
        reward = 0.0
        info = {}
        
        # Check for idle critical resources while ESI-1 patients wait
        esi1_waiting = any(p.esi_level == 1 and p.status == "waiting" for p in patients)
        
        if esi1_waiting:
            idle_icu = resources.get("icu_beds_available", 0) > 0
            idle_vent = resources.get("ventilators_available", 0) > 0
            
            if idle_icu or idle_vent:
                reward += self.weights["idle_critical"]
                self.episode_stats["idle_critical_timesteps"] += 1
                info["idle_critical_resources"] = self.weights["idle_critical"]
        
        return reward, info
    
    def _check_safety_violations(self, patients: List[Patient]) -> bool:
        """Check for critical safety violations."""
        esi1_death = any(p.esi_level == 1 and p.status == "deceased" for p in patients)
        
        if esi1_death:
            self.episode_stats["esi1_deaths"] += 1
            return True
        
        return False
    
    def compute_episode_final_reward(self, patients: List[Patient]) -> float:
        """
        Compute final episode rewards for patient outcomes.
        
        Args:
            patients: Final patient states
            
        Returns:
            Additional reward for episode outcomes
        """
        reward = 0.0
        
        for patient in patients:
            if patient.esi_level == 1 and patient.status == "deceased":
                reward += self.weights["patient_death"]
                self.episode_stats["death_count"] += 1
            elif patient.esi_level == 1 and patient.status == "critical":
                reward += self.weights["esi1_deterioration"]
                self.episode_stats["esi1_deterioration_count"] += 1
            
            # Track total critical patients for safety scoring
            if patient.esi_level <= 2:
                self.episode_stats["total_critical_patients"] += 1
        
        return reward
    
    def get_episode_summary(self) -> Dict:
        """Get summary statistics for the episode."""
        return self.episode_stats.copy()


# Global reward engine instance
_reward_engine = None


def get_reward_engine() -> RewardEngine:
    """Get or create the global reward engine."""
    global _reward_engine
    if _reward_engine is None:
        _reward_engine = RewardEngine()
    return _reward_engine


def compute_reward(patients: List[Patient], 
                  actions: List[int], 
                  action_details: List[Dict],
                  resources: Dict,
                  current_timestep: int,
                  timestep_minutes: int = 5) -> Tuple[float, Dict]:
    """
    Compute reward for current timestep.
    
    Args:
        patients: List of all patients
        actions: List of actions taken
        action_details: Detailed action information
        resources: Current resource state
        current_timestep: Current simulation timestep
        timestep_minutes: Minutes per timestep
        
    Returns:
        Tuple of (reward, info_dict)
    """
    engine = get_reward_engine()
    return engine.compute_reward(patients, actions, action_details, resources, current_timestep, timestep_minutes)


def reset_reward_engine():
    """Reset the reward engine for new episode."""
    engine = get_reward_engine()
    engine.reset_episode_stats()
