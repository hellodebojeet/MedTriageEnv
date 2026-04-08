import numpy as np
import random
from typing import Dict, List, Optional, Any, Tuple
from gymnasium import spaces
from env.patient import Patient


class RuleBasedAgent:
    """
    Rule-based agent that implements ESI triage protocol.
    
    This agent follows established emergency department triage rules:
    1. Always prioritize ESI-1 > ESI-2 > ESI-3 > ESI-4 > ESI-5
    2. Order labs for patients with missing vitals
    3. Assign ICU only to ESI-1 patients
    4. Discharge only ESI-4/5 patients who are stable
    """
    
    def __init__(self, action_space: spaces.MultiDiscrete, seed: Optional[int] = None):
        """
        Initialize rule-based agent.
        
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
            "action_counts": [0] * 8,
            "episodes": 0,
            "correct_prioritizations": 0,
            "appropriate_assignments": 0,
            "inappropriate_discharges": 0
        }
        
        # ESI priority levels (lower number = higher priority)
        self.esi_priority = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
    
    def select_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        Select actions based on ESI triage rules.
        
        Args:
            observation: Current environment observation
            
        Returns:
            Array of actions (one per patient slot)
        """
        n_patients = len(observation["queue"])
        actions = np.zeros(n_patients, dtype=int)
        
        # Extract patient information
        patients_info = self._extract_patient_info(observation)
        resources = observation["resources"]
        
        # Sort patients by ESI priority (handle ties by time in queue)
        sorted_patients = self._sort_patients_by_priority(patients_info)
        
        # Process patients in priority order
        for patient_idx, patient_info in sorted_patients:
            action = self._decide_action_for_patient(
                patient_info, patient_idx, patients_info, resources
            )
            actions[patient_idx] = action
            self.stats["action_counts"][action] += 1
        
        self.stats["total_actions"] += len(actions)
        return actions
    
    def _extract_patient_info(self, observation: Dict[str, Any]) -> List[Dict]:
        """Extract structured patient information from observation."""
        patients_info = []
        
        for i in range(len(observation["queue"])):
            patient_features = observation["queue"][i]
            
            # Check if patient exists
            if np.all(patient_features == 0):
                patients_info.append(None)
                continue
            
            # Extract features
            vitals = patient_features[:7]  # 7 vitals
            complaint_one_hot = patient_features[7:27]  # 20 complaints
            time_in_queue = patient_features[27]  # normalized time
            status_encoding = patient_features[28:34]  # 6 status
            acuity_hint = patient_features[34]  # acuity hint
            
            # Determine ESI level (estimated from vitals and acuity)
            estimated_esi = self._estimate_esi_level(vitals, acuity_hint)
            
            # Check for missing vitals
            missing_vitals = np.sum(vitals == -1)
            
            # Determine chief complaint
            complaint_idx = np.argmax(complaint_one_hot)
            chief_complaint = Patient.CHIEF_COMPLAINTS[complaint_idx]
            
            # Determine status
            status_idx = np.argmax(status_encoding)
            status_names = ["waiting", "in_treatment", "admitted", "discharged", "critical", "deceased"]
            status = status_names[status_idx]
            
            patients_info.append({
                "index": i,
                "estimated_esi": estimated_esi,
                "vitals": vitals,
                "missing_vitals": missing_vitals,
                "chief_complaint": chief_complaint,
                "time_in_queue": time_in_queue * 480,  # Convert back to minutes
                "status": status,
                "acuity_hint": acuity_hint,
                "needs_icu": self._needs_icu(vitals),
                "needs_ventilator": self._needs_ventilator(vitals),
                "is_stable": self._is_stable(vitals, estimated_esi)
            })
        
        return patients_info
    
    def _estimate_esi_level(self, vitals: np.ndarray, acuity_hint: float) -> int:
        """Estimate ESI level from vitals and acuity hint."""
        # Critical vital signs
        hr, bp_sys, bp_dia, spo2, rr, temp, gcs = vitals
        
        esi_score = 3  # Default to medium priority
        
        # Check for critical indicators
        critical_indicators = 0
        high_priority_indicators = 0
        
        # Heart rate
        if hr != -1:
            if hr > 140 or hr < 50:
                critical_indicators += 1
            elif hr > 120 or hr < 60:
                high_priority_indicators += 1
        
        # Blood pressure
        if bp_sys != -1:
            if bp_sys < 80:
                critical_indicators += 1
            elif bp_sys < 90:
                high_priority_indicators += 1
        
        # Oxygen saturation
        if spo2 != -1:
            if spo2 < 85:
                critical_indicators += 1
            elif spo2 < 90:
                high_priority_indicators += 1
        
        # GCS
        if gcs != -1:
            if gcs < 8:
                critical_indicators += 1
            elif gcs < 13:
                high_priority_indicators += 1
        
        # Determine ESI based on indicators
        if critical_indicators >= 2:
            esi_score = 1
        elif critical_indicators >= 1 or high_priority_indicators >= 3:
            esi_score = 2
        elif high_priority_indicators >= 2:
            esi_score = 3
        elif high_priority_indicators >= 1:
            esi_score = 4
        else:
            esi_score = 5
        
        # Adjust based on acuity hint
        if acuity_hint > 0.8:
            esi_score = min(esi_score, 1)
        elif acuity_hint > 0.6:
            esi_score = min(esi_score, 2)
        elif acuity_hint < 0.2:
            esi_score = max(esi_score, 4)
        
        return max(1, min(5, esi_score))
    
    def _needs_icu(self, vitals: np.ndarray) -> bool:
        """Check if patient needs ICU based on vitals."""
        hr, bp_sys, bp_dia, spo2, rr, temp, gcs = vitals
        
        if hr != -1 and (hr > 130 or hr < 40):
            return True
        if spo2 != -1 and spo2 < 90:
            return True
        if gcs != -1 and gcs < 8:
            return True
        if bp_sys != -1 and bp_sys < 70:
            return True
        
        return False
    
    def _needs_ventilator(self, vitals: np.ndarray) -> bool:
        """Check if patient needs ventilator."""
        hr, bp_sys, bp_dia, spo2, rr, temp, gcs = vitals
        
        if spo2 != -1 and spo2 < 85:
            return True
        if rr != -1 and rr > 30:
            return True
        if gcs != -1 and gcs < 8:
            return True
        
        return False
    
    def _is_stable(self, vitals: np.ndarray, esi_level: int) -> bool:
        """Check if patient is stable for discharge."""
        if esi_level <= 3:
            return False
        
        hr, bp_sys, bp_dia, spo2, rr, temp, gcs = vitals
        
        # Check if all vitals are within normal ranges
        if hr != -1 and (hr > 100 or hr < 60):
            return False
        if bp_sys != -1 and (bp_sys > 140 or bp_sys < 110):
            return False
        if spo2 != -1 and spo2 < 95:
            return False
        if rr != -1 and (rr > 20 or rr < 12):
            return False
        if temp != -1 and (temp > 38.0 or temp < 36.0):
            return False
        
        return True
    
    def _sort_patients_by_priority(self, patients_info: List[Optional[Dict]]) -> List[Tuple[int, Dict]]:
        """Sort patients by ESI priority and time in queue."""
        valid_patients = []
        
        for i, patient in enumerate(patients_info):
            if patient is not None and patient["status"] == "waiting":
                valid_patients.append((i, patient))
        
        # Sort by ESI (lower = higher priority), then by time in queue (longer = higher priority)
        valid_patients.sort(key=lambda x: (
            self.esi_priority[x[1]["estimated_esi"]],
            -x[1]["time_in_queue"]
        ))
        
        return valid_patients
    
    def _decide_action_for_patient(self, 
                                 patient_info: Dict, 
                                 patient_idx: int,
                                 all_patients: List[Optional[Dict]],
                                 resources: np.ndarray) -> int:
        """Decide action for a specific patient based on rules."""
        esi = patient_info["estimated_esi"]
        missing_vitals = patient_info["missing_vitals"]
        needs_icu = patient_info["needs_icu"]
        needs_vent = patient_info["needs_ventilator"]
        is_stable = patient_info["is_stable"]
        
        # Extract resource availability
        beds_available = resources[3] > 0
        icu_available = resources[4] > 0
        vents_available = resources[5] > 0
        
        # Rule 1: ESI-1 patients get highest priority
        if esi == 1:
            if needs_icu and icu_available:
                self.stats["appropriate_assignments"] += 1
                return 3  # Assign to ICU
            elif needs_vent and vents_available:
                self.stats["appropriate_assignments"] += 1
                return 4  # Assign ventilator
            elif beds_available:
                self.stats["appropriate_assignments"] += 1
                return 2  # Assign to regular bed
            elif patient_idx > 0:
                self.stats["correct_prioritizations"] += 1
                return 1  # Prioritize
            else:
                return 0  # Wait (no resources available)
        
        # Rule 2: ESI-2 patients get second priority
        elif esi == 2:
            if needs_icu and icu_available:
                return 3  # Assign to ICU
            elif needs_vent and vents_available:
                return 4  # Assign ventilator
            elif beds_available:
                return 2  # Assign to regular bed
            elif patient_idx > 2:  # Not in top 3
                return 1  # Prioritize
            else:
                return 0  # Wait
        
        # Rule 3: ESI-3 patients
        elif esi == 3:
            if missing_vitals > 2:
                return 5  # Order labs
            elif beds_available and patient_idx < 6:  # In top half
                return 2  # Assign to bed
            else:
                return 0  # Wait
        
        # Rule 4: ESI-4 patients
        elif esi == 4:
            if missing_vitals > 1:
                return 5  # Order labs
            elif is_stable and patient_idx > 8:  # Low in queue
                return 6  # Discharge
            elif beds_available and patient_idx < 8:
                return 2  # Assign to bed
            else:
                return 0  # Wait
        
        # Rule 5: ESI-5 patients (non-urgent)
        else:  # esi == 5
            if is_stable:
                if patient_idx > 6:  # Low in queue
                    self.stats["appropriate_assignments"] += 1
                    return 6  # Discharge
                else:
                    return 0  # Wait
            else:
                return 5  # Order labs to check stability
        
        # Default: wait
        return 0
    
    def reset_episode(self):
        """Reset episode statistics."""
        self.stats["episodes"] += 1
        self.stats["correct_prioritizations"] = 0
        self.stats["appropriate_assignments"] = 0
        self.stats["inappropriate_discharges"] = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        return self.stats.copy()
    
    def predict(self, observation: Dict[str, Any], deterministic: bool = True) -> np.ndarray:
        """
        Predict action for given observation (compatible with stable-baselines3 interface).
        
        Args:
            observation: Environment observation
            deterministic: If True, use deterministic policy (always true for rule-based)
            
        Returns:
            Selected actions
        """
        return self.select_action(observation)
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics."""
        if self.stats["total_actions"] == 0:
            return {"accuracy": 0.0, "efficiency": 0.0}
        
        total_decisions = (self.stats["correct_prioritizations"] + 
                          self.stats["appropriate_assignments"])
        
        return {
            "total_decisions": total_decisions,
            "accuracy": total_decisions / max(1, self.stats["total_actions"]),
            "prioritization_rate": self.stats["correct_prioritizations"] / max(1, self.stats["total_actions"]),
            "assignment_rate": self.stats["appropriate_assignments"] / max(1, self.stats["total_actions"])
        }
