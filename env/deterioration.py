import numpy as np
from typing import Dict, Tuple
from .patient import Patient


class DeteriorationEngine:
    """Markov transition model for patient deterioration."""
    
    def __init__(self, seed: int = None):
        """Initialize deterioration engine with optional random seed."""
        self.rng = np.random.default_rng(seed)
        
        # Base transition probabilities for each ESI level
        self.base_transitions = {
            1: {  # ESI-1: Critical patients
                "stable_to_unstable": 0.05,
                "unstable_to_critical": 0.15,
                "critical_to_deceased": 0.08
            },
            2: {  # ESI-2: High priority
                "stable_to_unstable": 0.03,
                "unstable_to_critical": 0.08,
                "critical_to_deceased": 0.04
            },
            3: {  # ESI-3: Medium priority
                "stable_to_unstable": 0.02,
                "unstable_to_critical": 0.05,
                "critical_to_deceased": 0.02
            },
            4: {  # ESI-4: Low priority
                "stable_to_unstable": 0.01,
                "unstable_to_critical": 0.02,
                "critical_to_deceased": 0.01
            },
            5: {  # ESI-5: Non-urgent
                "stable_to_unstable": 0.005,
                "unstable_to_critical": 0.01,
                "critical_to_deceased": 0.005
            }
        }
        
        # Time-based modifiers (longer wait = higher deterioration risk)
        self.time_modifiers = {
            "short": 1.0,      # < 30 minutes
            "medium": 1.5,     # 30-60 minutes
            "long": 2.0,       # 60-120 minutes
            "extended": 3.0    # > 120 minutes
        }
        
        # Vital-based deterioration factors
        self.vital_risk_factors = {
            "hr": {"low": 40, "high": 130, "risk_multiplier": 1.5},
            "bp_sys": {"low": 70, "high": 200, "risk_multiplier": 1.3},
            "spo2": {"low": 90, "high": 100, "risk_multiplier": 2.0},
            "rr": {"low": 8, "high": 30, "risk_multiplier": 1.4},
            "temp": {"low": 35.0, "high": 40.0, "risk_multiplier": 1.2},
            "gcs": {"low": 8, "high": 15, "risk_multiplier": 2.5}
        }
    
    def _get_time_category(self, time_in_queue: float) -> str:
        """Categorize wait time for modifier calculation."""
        if time_in_queue < 30:
            return "short"
        elif time_in_queue < 60:
            return "medium"
        elif time_in_queue < 120:
            return "long"
        else:
            return "extended"
    
    def _calculate_vital_risk_multiplier(self, patient: Patient) -> float:
        """Calculate risk multiplier based on current vitals."""
        multiplier = 1.0
        vitals = patient.vitals
        
        for vital, config in self.vital_risk_factors.items():
            if vital in vitals and vitals[vital] is not None:
                value = vitals[vital]
                if value < config["low"] or value > config["high"]:
                    multiplier *= config["risk_multiplier"]
        
        return multiplier
    
    def _get_transition_probabilities(self, patient: Patient) -> Dict[str, float]:
        """Calculate transition probabilities for a specific patient."""
        base_probs = self.base_transitions[patient.esi_level]
        
        # Apply time modifier
        time_cat = self._get_time_category(patient.time_in_queue)
        time_mod = self.time_modifiers[time_cat]
        
        # Apply vital risk multiplier
        vital_mod = self._calculate_vital_risk_multiplier(patient)
        
        # Apply patient-specific deterioration rate
        patient_mod = 1.0 + patient.deterioration_rate * 2.0
        
        # Calculate final probabilities
        final_probs = {}
        for transition, base_prob in base_probs.items():
            final_prob = base_prob * time_mod * vital_mod * patient_mod
            final_probs[transition] = min(final_prob, 0.5)  # Cap at 50% per timestep
        
        return final_probs
    
    def _determine_health_state(self, patient: Patient) -> str:
        """Determine current health state based on vitals and status."""
        if patient.status == "deceased":
            return "deceased"
        elif patient.status == "critical":
            return "critical"
        elif patient.status == "in_treatment" or patient.status == "admitted":
            return "stable"  # Being treated
        else:
            # Check vitals for unstable indicators
            vitals = patient.vitals
            unstable_count = 0
            
            hr = vitals.get("hr")
            bp_sys = vitals.get("bp_sys")
            spo2 = vitals.get("spo2")
            gcs = vitals.get("gcs")
            
            if hr is not None and (hr < 50 or hr > 120):
                unstable_count += 1
            if bp_sys is not None and (bp_sys < 80 or bp_sys > 180):
                unstable_count += 1
            if spo2 is not None and spo2 < 92:
                unstable_count += 1
            if gcs is not None and gcs < 13:
                unstable_count += 1
            
            return "unstable" if unstable_count >= 2 else "stable"
    
    def _apply_deterioration_to_vitals(self, patient: Patient, deterioration_type: str):
        """Apply deterioration effects to patient vitals."""
        vitals = patient.vitals
        
        if deterioration_type == "stable_to_unstable":
            # Mild deterioration
            if vitals.get("hr") is not None:
                vitals["hr"] += self.rng.uniform(-5, 15)
            if vitals.get("bp_sys") is not None:
                vitals["bp_sys"] += self.rng.uniform(-10, 5)
            if vitals.get("spo2") is not None:
                vitals["spo2"] += self.rng.uniform(-3, 0)
                
        elif deterioration_type == "unstable_to_critical":
            # Moderate deterioration
            if vitals.get("hr") is not None:
                vitals["hr"] += self.rng.uniform(10, 30)
            if vitals.get("bp_sys") is not None:
                vitals["bp_sys"] += self.rng.uniform(-20, -5)
            if vitals.get("spo2") is not None:
                vitals["spo2"] += self.rng.uniform(-8, -2)
            if vitals.get("gcs") is not None:
                vitals["gcs"] = max(3, vitals["gcs"] + self.rng.integers(-3, 0))
                
        elif deterioration_type == "critical_to_deceased":
            # Severe deterioration leading to death
            if vitals.get("hr") is not None:
                vitals["hr"] = self.rng.choice([0, 200, 40])  # Asystole or extreme values
            if vitals.get("bp_sys") is not None:
                vitals["bp_sys"] = self.rng.choice([0, 60])  # No BP or severe hypotension
            if vitals.get("spo2") is not None:
                vitals["spo2"] = self.rng.uniform(0, 70)  # Severe hypoxia
            if vitals.get("gcs") is not None:
                vitals["gcs"] = 3  # Deep coma
    
    def update_patient(self, patient: Patient, elapsed_time: float) -> Patient:
        """
        Update patient state based on elapsed time and deterioration model.
        
        Args:
            patient: Current patient state
            elapsed_time: Time elapsed in minutes (typically 5 minutes per timestep)
            
        Returns:
            Updated patient with potentially deteriorated condition
        """
        # Only update waiting patients (not in treatment)
        if patient.status != "waiting":
            return patient
        
        # Update time in queue
        patient.time_in_queue += elapsed_time
        
        # Get current health state
        current_state = self._determine_health_state(patient)
        
        # Skip deterioration if already deceased
        if current_state == "deceased":
            patient.status = "deceased"
            return patient
        
        # Get transition probabilities
        transition_probs = self._get_transition_probabilities(patient)
        
        # Check for state transitions
        if current_state == "stable":
            if self.rng.random() < transition_probs.get("stable_to_unstable", 0):
                self._apply_deterioration_to_vitals(patient, "stable_to_unstable")
                patient.status = "critical"  # Unstable patients show as critical in our simplified model
                
        elif current_state == "unstable":
            if self.rng.random() < transition_probs.get("unstable_to_critical", 0):
                self._apply_deterioration_to_vitals(patient, "unstable_to_critical")
                patient.status = "critical"
                
        elif current_state == "critical":
            if self.rng.random() < transition_probs.get("critical_to_deceased", 0):
                self._apply_deterioration_to_vitals(patient, "critical_to_deceased")
                patient.status = "deceased"
        
        return patient


# Global deterioration engine instance
_deterioration_engine = None


def get_deterioration_engine(seed: int = None) -> DeteriorationEngine:
    """Get or create the global deterioration engine."""
    global _deterioration_engine
    if _deterioration_engine is None:
        _deterioration_engine = DeteriorationEngine(seed)
    return _deterioration_engine


def update_patient(patient: Patient, elapsed_time: float, seed: int = None) -> Patient:
    """
    Update patient condition using the deterioration engine.
    
    Args:
        patient: Patient to update
        elapsed_time: Time elapsed in minutes
        seed: Optional random seed for reproducibility
        
    Returns:
        Updated patient
    """
    engine = get_deterioration_engine(seed)
    return engine.update_patient(patient.copy(), elapsed_time)
