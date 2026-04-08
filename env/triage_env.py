import gymnasium as gym
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import random

from .patient import Patient
from .deterioration import update_patient
from .uncertainty import get_uncertainty_engine, mask_vitals
from .reward import get_reward_engine, reset_reward_engine, compute_reward
from data.synthetic_generator import SyntheticPatientGenerator


@dataclass
class TriageConfig:
    """Configuration for the triage environment."""
    n_beds: int = 8
    n_icu_beds: int = 2
    n_ventilators: int = 2
    max_patients_in_queue: int = 12
    sim_duration_minutes: int = 480  # 8-hour shift
    timestep_minutes: int = 5
    missingness_rate: float = 0.25
    n_initial_patients: int = 8
    arrival_rate: float = 1.2  # patients per timestep (Poisson)
    seed: Optional[int] = None


class TriageEnv(gym.Env):
    """
    Main Gym environment for emergency room triage simulation.
    
    This environment simulates an emergency room where an AI agent must
    triage patients by prioritizing care, assigning resources, and making
    discharge decisions under uncertainty.
    """
    
    def __init__(self, config: TriageConfig = None):
        """
        Initialize the triage environment.
        
        Args:
            config: Environment configuration
        """
        super().__init__()
        
        # Configuration
        self.config = config if config else TriageConfig()
        
        # Set random seed if provided
        if self.config.seed is not None:
            np.random.seed(self.config.seed)
            random.seed(self.config.seed)
        
        # Initialize components
        self.patient_generator = SyntheticPatientGenerator(seed=self.config.seed)
        self.uncertainty_engine = get_uncertainty_engine(
            self.config.missingness_rate, seed=self.config.seed
        )
        self.reward_engine = get_reward_engine()
        
        # Environment state
        self.patients: List[Optional[Patient]] = []
        self.current_timestep = 0
        self.total_timesteps = self.config.sim_duration_minutes // self.config.timestep_minutes
        self.sim_time = 0.0  # Current simulation time in minutes
        
        # Resource tracking
        self.resources = {
            "beds_used": 0,
            "icu_beds_used": 0,
            "ventilators_used": 0,
            "beds_available": self.config.n_beds,
            "icu_beds_available": self.config.n_icu_beds,
            "ventilators_available": self.config.n_ventilators
        }
        
        # Define action and observation spaces
        self._setup_spaces()
        
        # Statistics tracking
        self.episode_stats = {
            "total_patients": 0,
            "deaths": 0,
            "critical_missed": 0,
            "total_reward": 0.0,
            "timesteps": 0
        }
    
    def _setup_spaces(self):
        """Setup action and observation spaces."""
        # Action space: For each patient slot (0-11), choose action (0-7)
        # Actions: 0=wait, 1=prioritize, 2=regular_bed, 3=icu_bed, 4=ventilator, 
        #          5=order_labs, 6=discharge, 7=recheck
        self.action_space = gym.spaces.MultiDiscrete(
            [8] * self.config.max_patients_in_queue
        )
        
        # Observation space: Complex nested structure
        # Queue: matrix of patient features (max_patients x feature_dim)
        # Resources: vector of available resources
        # Time: normalized simulation time
        
        # Patient feature dimensions:
        # - 7 normalized vitals
        # - 20 one-hot chief complaints  
        # - 1 normalized time in queue
        # - 6 one-hot status encoding
        # - 1 noisy acuity hint
        patient_feature_dim = 7 + 20 + 1 + 6 + 1
        
        self.observation_space = gym.spaces.Dict({
            "queue": gym.spaces.Box(
                low=-1.0, 
                high=1.0, 
                shape=(self.config.max_patients_in_queue, patient_feature_dim),
                dtype=np.float32
            ),
            "resources": gym.spaces.Box(
                low=0.0, 
                high=1.0, 
                shape=(6,),  # beds_used, icu_used, vents_used, beds_avail, icu_avail, vents_avail
                dtype=np.float32
            ),
            "time": gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32),
            "timestep": gym.spaces.Discrete(self.total_timesteps)
        })
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict, Dict]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options
            
        Returns:
            Tuple of (observation, info)
        """
        # Set seed if provided
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            self.config.seed = seed
        
        # Reset environment state
        self.patients = []
        self.current_timestep = 0
        self.sim_time = 0.0
        
        # Reset resources
        self.resources = {
            "beds_used": 0,
            "icu_beds_used": 0,
            "ventilators_used": 0,
            "beds_available": self.config.n_beds,
            "icu_beds_available": self.config.n_icu_beds,
            "ventilators_available": self.config.n_ventilators
        }
        
        # Reset reward engine
        reset_reward_engine()
        
        # Reset statistics
        self.episode_stats = {
            "total_patients": 0,
            "deaths": 0,
            "critical_missed": 0,
            "total_reward": 0.0,
            "timesteps": 0
        }
        
        # Generate initial patients
        self._generate_initial_patients()
        
        # Apply uncertainty to initial patients
        self._apply_uncertainty_to_patients()
        
        # Get initial observation
        obs = self._get_observation()
        
        # Info dictionary
        info = {
            "timestep": self.current_timestep,
            "sim_time": self.sim_time,
            "n_patients": len([p for p in self.patients if p is not None]),
            "resources": self.resources.copy(),
            "episode_stats": self.episode_stats.copy()
        }
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        """
        Execute one timestep in the environment.
        
        Args:
            action: Array of actions for each patient slot
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Process actions
        action_details = self._process_actions(action)
        
        # Update patient states (deterioration)
        self._update_patients()
        
        # Generate new patient arrivals
        self._generate_arrivals()
        
        # Apply uncertainty to all patients
        self._apply_uncertainty_to_patients()
        
        # Compute reward
        reward, reward_info = compute_reward(
            self.patients, 
            action, 
            action_details,
            self.resources,
            self.current_timestep,
            self.config.timestep_minutes
        )
        
        # Update statistics
        self.episode_stats["total_reward"] += reward
        self.episode_stats["timesteps"] += 1
        
        # Advance time
        self.current_timestep += 1
        self.sim_time += self.config.timestep_minutes
        
        # Check termination conditions
        terminated = self._check_termination()
        truncated = self.current_timestep >= self.total_timesteps
        
        # Get observation
        obs = self._get_observation()
        
        # Info dictionary
        info = {
            "timestep": self.current_timestep,
            "sim_time": self.sim_time,
            "n_patients": len([p for p in self.patients if p is not None]),
            "resources": self.resources.copy(),
            "reward_info": reward_info,
            "episode_stats": self.episode_stats.copy()
        }
        
        return obs, reward, terminated, truncated, info
    
    def _process_actions(self, actions: np.ndarray) -> List[Dict]:
        """Process actions for each patient slot."""
        action_details = []
        
        for i, action in enumerate(actions):
            detail = {"patient_slot": i, "action": action}
            
            if i >= len(self.patients) or self.patients[i] is None:
                action_details.append(detail)
                continue
            
            patient = self.patients[i]
            detail["patient_id"] = patient.id
            
            if action == 0:  # Wait
                pass  # No action taken
                
            elif action == 1:  # Prioritize
                # Move patient to front of queue
                if i > 0:
                    self.patients.insert(0, self.patients.pop(i))
                    detail["result"] = "prioritized"
                    
            elif action == 2:  # Assign to regular bed
                if self.resources["beds_available"] > 0:
                    patient.status = "in_treatment"
                    self.resources["beds_used"] += 1
                    self.resources["beds_available"] -= 1
                    detail["result"] = "assigned_bed"
                else:
                    detail["result"] = "no_beds_available"
                    
            elif action == 3:  # Assign to ICU bed
                if self.resources["icu_beds_available"] > 0:
                    patient.status = "in_treatment"
                    self.resources["icu_beds_used"] += 1
                    self.resources["icu_beds_available"] -= 1
                    detail["result"] = "assigned_icu"
                else:
                    detail["result"] = "no_icu_available"
                    
            elif action == 4:  # Assign ventilator
                if self.resources["ventilators_available"] > 0:
                    patient.status = "in_treatment"
                    self.resources["ventilators_used"] += 1
                    self.resources["ventilators_available"] -= 1
                    detail["result"] = "assigned_ventilator"
                else:
                    detail["result"] = "no_ventilators_available"
                    
            elif action == 5:  # Order labs
                # Lab ordering handled by uncertainty engine
                detail["result"] = "labs_ordered"
                
            elif action == 6:  # Discharge
                if patient.esi_level >= 4:
                    patient.status = "discharged"
                    # Free up resources if patient was using them
                    self._free_patient_resources(patient)
                    detail["result"] = "discharged"
                else:
                    detail["result"] = "discharge_inappropriate"
                    
            elif action == 7:  # Request recheck
                # Recheck vitals - this would trigger new vital measurement
                detail["result"] = "recheck_requested"
            
            action_details.append(detail)
        
        return action_details
    
    def _update_patients(self):
        """Update patient states through deterioration."""
        for i, patient in enumerate(self.patients):
            if patient is not None and patient.status == "waiting":
                # Apply deterioration
                updated_patient = update_patient(
                    patient, 
                    self.config.timestep_minutes, 
                    seed=self.config.seed
                )
                self.patients[i] = updated_patient
                
                # Update death statistics
                if updated_patient.status == "deceased":
                    self.episode_stats["deaths"] += 1
                    if updated_patient.esi_level <= 2:
                        self.episode_stats["critical_missed"] += 1
    
    def _generate_initial_patients(self):
        """Generate initial patient population."""
        for _ in range(self.config.n_initial_patients):
            patient = self.patient_generator.generate_patient(
                arrival_time=0.0,
                seed=self.config.seed
            )
            self.patients.append(patient)
            self.episode_stats["total_patients"] += 1
    
    def _generate_arrivals(self):
        """Generate new patient arrivals based on Poisson process."""
        # Number of arrivals this timestep
        n_arrivals = np.random.poisson(self.config.arrival_rate)
        
        for _ in range(n_arrivals):
            if len(self.patients) < self.config.max_patients_in_queue:
                patient = self.patient_generator.generate_patient(
                    arrival_time=self.sim_time,
                    seed=self.config.seed
                )
                self.patients.append(patient)
                self.episode_stats["total_patients"] += 1
    
    def _apply_uncertainty_to_patients(self):
        """Apply uncertainty (missing data, noise) to all patients."""
        for i, patient in enumerate(self.patients):
            if patient is not None:
                # Apply masking and noise
                masked_patient = mask_vitals(
                    patient, 
                    self.config.missingness_rate,
                    seed=self.config.seed
                )
                self.patients[i] = masked_patient
    
    def _free_patient_resources(self, patient: Patient):
        """Free resources used by a discharged/admitted patient."""
        # This is simplified - in reality, we'd track which resources each patient uses
        if patient.needs_icu():
            self.resources["icu_beds_used"] = max(0, self.resources["icu_beds_used"] - 1)
            self.resources["icu_beds_available"] += 1
        elif patient.status in ["in_treatment", "admitted"]:
            self.resources["beds_used"] = max(0, self.resources["beds_used"] - 1)
            self.resources["beds_available"] += 1
            
        if patient.needs_ventilator():
            self.resources["ventilators_used"] = max(0, self.resources["ventilators_used"] - 1)
            self.resources["ventilators_available"] += 1
    
    def _get_observation(self) -> Dict:
        """Get current observation of the environment."""
        # Patient queue matrix
        queue_matrix = np.zeros(
            (self.config.max_patients_in_queue, 35),  # 35 features per patient
            dtype=np.float32
        )
        
        for i, patient in enumerate(self.patients):
            if i >= self.config.max_patients_in_queue:
                break
                
            if patient is not None:
                # Stack patient features
                features = np.concatenate([
                    patient.get_vital_array(),           # 7 vitals
                    patient.get_complaint_one_hot(),     # 20 complaints
                    np.array([patient.time_in_queue / 480.0]),  # normalized time
                    patient.get_status_encoding(),       # 6 status
                    np.array([self.uncertainty_engine.get_noisy_acuity_hint(patient)])  # acuity hint
                ])
                queue_matrix[i] = features
        
        # Resource vector (normalized)
        resource_vector = np.array([
            self.resources["beds_used"] / self.config.n_beds,
            self.resources["icu_beds_used"] / self.config.n_icu_beds,
            self.resources["ventilators_used"] / self.config.n_ventilators,
            self.resources["beds_available"] / self.config.n_beds,
            self.resources["icu_beds_available"] / self.config.n_icu_beds,
            self.resources["ventilators_available"] / self.config.n_ventilators
        ], dtype=np.float32)
        
        # Time vector
        time_vector = np.array([self.sim_time / self.config.sim_duration_minutes], dtype=np.float32)
        
        return {
            "queue": queue_matrix,
            "resources": resource_vector,
            "time": time_vector,
            "timestep": self.current_timestep
        }
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate early."""
        # Terminate if all critical patients have been processed
        # and no new arrivals have occurred for a while
        waiting_patients = [p for p in self.patients if p and p.status == "waiting"]
        critical_waiting = [p for p in waiting_patients if p.esi_level <= 2]
        
        # If no critical patients waiting and we're past halfway, consider termination
        if not critical_waiting and self.current_timestep > self.total_timesteps // 2:
            return True
        
        return False
    
    def render(self, mode="human"):
        """Render the current environment state."""
        if mode == "human":
            self._render_ascii()
        elif mode == "rgb_array":
            pass  # Not implemented
    
    def _render_ascii(self):
        """Render environment as ASCII table."""
        print(f"\n{'='*80}")
        print(f"TRIAGE ENVIRONMENT - Timestep {self.current_timestep} (Time: {self.sim_time:.1f} min)")
        print(f"{'='*80}")
        
        # Resource status
        print(f"Resources: Beds: {self.resources['beds_used']}/{self.config.n_beds} | "
              f"ICU: {self.resources['icu_beds_used']}/{self.config.n_icu_beds} | "
              f"Ventilators: {self.resources['ventilators_used']}/{self.config.n_ventilators}")
        print()
        
        # Patient queue
        print(f"{'ID':<6} {'Age':<4} {'Complaint':<15} {'ESI':<4} {'Status':<12} {'Vitals':<30} {'Time':<8}")
        print("-" * 85)
        
        for i, patient in enumerate(self.patients):
            if patient is None:
                continue
                
            if i >= self.config.max_patients_in_queue:
                break
            
            # Format vitals display
            vitals_str = ""
            for vital, value in patient.vitals.items():
                if value is not None:
                    vitals_str += f"{vital}:{value:.0f} "
                else:
                    vitals_str += f"{vital}:? "
            
            print(f"{patient.id:<6} {patient.age:<4} {patient.chief_complaint[:15]:<15} "
                  f"{patient.esi_level:<4} {patient.status:<12} {vitals_str[:30]:<30} "
                  f"{patient.time_in_queue:.1f}")
        
        print(f"{'='*80}")
        print(f"Episode Stats: Total Patients: {self.episode_stats['total_patients']} | "
              f"Deaths: {self.episode_stats['deaths']} | "
              f"Critical Missed: {self.episode_stats['critical_missed']} | "
              f"Total Reward: {self.episode_stats['total_reward']:.1f}")
    
    def get_patient_summary(self) -> Dict:
        """Get summary of all patients in the environment."""
        summary = {
            "total_patients": len([p for p in self.patients if p is not None]),
            "waiting": len([p for p in self.patients if p and p.status == "waiting"]),
            "in_treatment": len([p for p in self.patients if p and p.status == "in_treatment"]),
            "critical": len([p for p in self.patients if p and p.is_critical()]),
            "deceased": len([p for p in self.patients if p and p.status == "deceased"]),
            "patients": []
        }
        
        for patient in self.patients:
            if patient is not None:
                summary["patients"].append({
                    "id": patient.id,
                    "age": patient.age,
                    "chief_complaint": patient.chief_complaint,
                    "esi_level": patient.esi_level,
                    "status": patient.status,
                    "time_in_queue": patient.time_in_queue,
                    "vitals": patient.vitals
                })
        
        return summary
