import numpy as np
import random
from typing import Dict, List, Optional
from env.patient import Patient


class SyntheticPatientGenerator:
    """Generates synthetic patients for ER triage simulation."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize patient generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Chief complaint to ESI probability distributions
        self.complaint_esi_probs = {
            "chest pain": {1: 0.15, 2: 0.35, 3: 0.30, 4: 0.15, 5: 0.05},
            "shortness of breath": {1: 0.20, 2: 0.40, 3: 0.25, 4: 0.10, 5: 0.05},
            "abdominal pain": {1: 0.05, 2: 0.15, 3: 0.35, 4: 0.30, 5: 0.15},
            "headache": {1: 0.05, 2: 0.10, 3: 0.30, 4: 0.35, 5: 0.20},
            "fever": {1: 0.05, 2: 0.15, 3: 0.30, 4: 0.35, 5: 0.15},
            "back pain": {1: 0.02, 2: 0.08, 3: 0.25, 4: 0.40, 5: 0.25},
            "nausea/vomiting": {1: 0.03, 2: 0.12, 3: 0.30, 4: 0.35, 5: 0.20},
            "dizziness": {1: 0.05, 2: 0.15, 3: 0.30, 4: 0.30, 5: 0.20},
            "weakness": {1: 0.08, 2: 0.22, 3: 0.30, 4: 0.25, 5: 0.15},
            "trauma": {1: 0.25, 2: 0.35, 3: 0.20, 4: 0.15, 5: 0.05},
            "laceration": {1: 0.05, 2: 0.15, 3: 0.30, 4: 0.35, 5: 0.15},
            "burn": {1: 0.15, 2: 0.25, 3: 0.30, 4: 0.20, 5: 0.10},
            "seizure": {1: 0.20, 2: 0.30, 3: 0.25, 4: 0.20, 5: 0.05},
            "overdose": {1: 0.30, 2: 0.40, 3: 0.20, 4: 0.08, 5: 0.02},
            "suicidal": {1: 0.25, 2: 0.35, 3: 0.25, 4: 0.10, 5: 0.05},
            "allergic reaction": {1: 0.15, 2: 0.30, 3: 0.30, 4: 0.20, 5: 0.05},
            "syncope": {1: 0.20, 2: 0.30, 3: 0.25, 4: 0.20, 5: 0.05},
            "palpitations": {1: 0.10, 2: 0.25, 3: 0.35, 4: 0.25, 5: 0.05},
            "cough": {1: 0.05, 2: 0.15, 3: 0.30, 4: 0.35, 5: 0.15},
            "urinary": {1: 0.02, 2: 0.08, 3: 0.25, 4: 0.40, 5: 0.25}
        }
        
        # Age distribution by complaint
        self.complaint_age_params = {
            "chest pain": {"mean": 55, "std": 15},
            "shortness of breath": {"mean": 60, "std": 20},
            "abdominal pain": {"mean": 40, "std": 18},
            "headache": {"mean": 35, "std": 15},
            "fever": {"mean": 30, "std": 20},
            "back pain": {"mean": 45, "std": 15},
            "nausea/vomiting": {"mean": 35, "std": 18},
            "dizziness": {"mean": 50, "std": 20},
            "weakness": {"mean": 65, "std": 15},
            "trauma": {"mean": 35, "std": 20},
            "laceration": {"mean": 30, "std": 15},
            "burn": {"mean": 35, "std": 18},
            "seizure": {"mean": 40, "std": 20},
            "overdose": {"mean": 30, "std": 12},
            "suicidal": {"mean": 35, "std": 15},
            "allergic reaction": {"mean": 30, "std": 15},
            "syncope": {"mean": 55, "std": 18},
            "palpitations": {"mean": 40, "std": 15},
            "cough": {"mean": 45, "std": 20},
            "urinary": {"mean": 50, "std": 18}
        }
        
        # Vital ranges by ESI level
        self.vital_ranges_by_esi = {
            1: {  # Critical
                "hr": (140, 180),
                "bp_sys": (70, 90),
                "bp_dia": (40, 50),
                "spo2": (70, 85),
                "rr": (25, 35),
                "temp": (35.5, 38.5),
                "gcs": (3, 8)
            },
            2: {  # High priority
                "hr": (110, 140),
                "bp_sys": (90, 120),
                "bp_dia": (50, 70),
                "spo2": (85, 92),
                "rr": (20, 28),
                "temp": (36.0, 39.0),
                "gcs": (9, 13)
            },
            3: {  # Medium priority
                "hr": (80, 110),
                "bp_sys": (110, 140),
                "bp_dia": (60, 80),
                "spo2": (92, 96),
                "rr": (16, 22),
                "temp": (36.5, 38.5),
                "gcs": (14, 15)
            },
            4: {  # Low priority
                "hr": (60, 90),
                "bp_sys": (120, 160),
                "bp_dia": (70, 90),
                "spo2": (96, 100),
                "rr": (12, 18),
                "temp": (36.0, 37.5),
                "gcs": (15, 15)
            },
            5: {  # Non-urgent
                "hr": (60, 80),
                "bp_sys": (110, 140),
                "bp_dia": (60, 80),
                "spo2": (98, 100),
                "rr": (12, 16),
                "temp": (36.5, 37.0),
                "gcs": (15, 15)
            }
        }
        
        # Deterioration rates by ESI level
        self.deterioration_rates = {
            1: 0.8,  # Very high deterioration risk
            2: 0.5,  # High deterioration risk
            3: 0.2,  # Medium deterioration risk
            4: 0.05, # Low deterioration risk
            5: 0.01  # Very low deterioration risk
        }
        
        # Pre-defined scenario seeds
        self.scenarios = {
            0: {"name": "routine_shift", "difficulty": "easy"},
            1: {"name": "mass_casualty", "difficulty": "hard"},
            2: {"name": "silent_deteriorator", "difficulty": "medium"},
            3: {"name": "resource_crunch", "difficulty": "hard"},
            4: {"name": "random_1", "difficulty": "medium"},
            5: {"name": "random_2", "difficulty": "easy"},
            6: {"name": "random_3", "difficulty": "medium"},
            7: {"name": "random_4", "difficulty": "hard"},
            8: {"name": "random_5", "difficulty": "easy"},
            9: {"name": "random_6", "difficulty": "medium"}
        }
        
        self.patient_counter = 0
    
    def generate_patient(self, arrival_time: float = 0.0, seed: Optional[int] = None) -> Patient:
        """
        Generate a synthetic patient.
        
        Args:
            arrival_time: Patient arrival time in minutes
            seed: Optional seed for this specific patient
            
        Returns:
            Generated Patient object
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Generate patient ID
        patient_id = f"P{self.patient_counter:04d}"
        self.patient_counter += 1
        
        # Choose chief complaint
        complaint = random.choice(Patient.CHIEF_COMPLAINTS)
        
        # Generate ESI level based on complaint
        esi_probs = self.complaint_esi_probs[complaint]
        esi_level = np.random.choice(list(esi_probs.keys()), p=list(esi_probs.values()))
        
        # Generate age
        age_params = self.complaint_age_params[complaint]
        age = max(18, int(np.random.normal(age_params["mean"], age_params["std"])))
        age = min(95, age)  # Cap at 95
        
        # Generate vitals based on ESI level
        vitals = self._generate_vitals(esi_level)
        
        # Calculate acuity score (0-1)
        acuity_score = self._calculate_acuity_score(vitals, esi_level)
        
        # Set deterioration rate
        deterioration_rate = self.deterioration_rates[esi_level]
        
        # Add some randomness to deterioration rate
        deterioration_rate += np.random.normal(0, 0.1)
        deterioration_rate = np.clip(deterioration_rate, 0.0, 1.0)
        
        return Patient(
            id=patient_id,
            age=age,
            chief_complaint=complaint,
            vitals=vitals,
            esi_level=esi_level,
            arrival_time=arrival_time,
            acuity_score=acuity_score,
            deterioration_rate=deterioration_rate,
            status="waiting",
            labs={},
            time_in_queue=0.0
        )
    
    def _generate_vitals(self, esi_level: int) -> Dict[str, float]:
        """Generate vitals based on ESI level."""
        vital_ranges = self.vital_ranges_by_esi[esi_level]
        vitals = {}
        
        for vital, (min_val, max_val) in vital_ranges.items():
            if vital == "gcs" and esi_level >= 4:
                # For low acuity patients, GCS is always 15
                vitals[vital] = 15.0
            else:
                # Generate value within range with some variation
                value = np.random.uniform(min_val, max_val)
                
                # Add some realistic variation
                if vital in ["hr", "bp_sys", "bp_dia", "rr"]:
                    value += np.random.normal(0, 5)  # Add noise
                elif vital == "temp":
                    value += np.random.normal(0, 0.5)
                
                # Clamp to reasonable ranges
                if vital == "hr":
                    value = np.clip(value, 30, 200)
                elif vital == "bp_sys":
                    value = np.clip(value, 50, 250)
                elif vital == "bp_dia":
                    value = np.clip(value, 30, 150)
                elif vital == "spo2":
                    value = np.clip(value, 50, 100)
                elif vital == "rr":
                    value = np.clip(value, 4, 50)
                elif vital == "temp":
                    value = np.clip(value, 34.0, 42.0)
                elif vital == "gcs":
                    value = np.clip(int(value), 3, 15)
                
                vitals[vital] = float(value)
        
        return vitals
    
    def _calculate_acuity_score(self, vitals: Dict[str, float], esi_level: int) -> float:
        """Calculate acuity score from vitals and ESI level."""
        # Base acuity from ESI level
        base_acuity = {
            1: 0.9,
            2: 0.7,
            3: 0.5,
            4: 0.3,
            5: 0.1
        }[esi_level]
        
        # Adjust based on vitals
        vital_adjustments = 0.0
        
        # Heart rate adjustments
        hr = vitals.get("hr", 80)
        if hr > 140 or hr < 50:
            vital_adjustments += 0.1
        elif hr > 120 or hr < 60:
            vital_adjustments += 0.05
        
        # Blood pressure adjustments
        bp_sys = vitals.get("bp_sys", 120)
        if bp_sys < 80:
            vital_adjustments += 0.15
        elif bp_sys < 90:
            vital_adjustments += 0.08
        
        # Oxygen saturation adjustments
        spo2 = vitals.get("spo2", 98)
        if spo2 < 85:
            vital_adjustments += 0.15
        elif spo2 < 90:
            vital_adjustments += 0.08
        elif spo2 < 94:
            vital_adjustments += 0.03
        
        # GCS adjustments
        gcs = vitals.get("gcs", 15)
        if gcs < 8:
            vital_adjustments += 0.2
        elif gcs < 13:
            vital_adjustments += 0.1
        
        # Combine base acuity with vital adjustments
        acuity_score = base_acuity + vital_adjustments
        
        # Add some noise
        acuity_score += np.random.normal(0, 0.05)
        
        # Clamp to valid range
        return np.clip(acuity_score, 0.0, 1.0)
    
    def generate_scenario_patients(self, scenario_seed: int, n_patients: int = 10) -> List[Patient]:
        """
        Generate patients for a specific scenario.
        
        Args:
            scenario_seed: Scenario seed (0-9)
            n_patients: Number of patients to generate
            
        Returns:
            List of generated patients
        """
        if scenario_seed not in self.scenarios:
            raise ValueError(f"Invalid scenario seed: {scenario_seed}")
        
        scenario = self.scenarios[scenario_seed]
        np.random.seed(scenario_seed)
        random.seed(scenario_seed)
        
        patients = []
        
        if scenario_seed == 0:  # Routine shift
            # Mix of ESI 2-4 patients
            for i in range(n_patients):
                patient = self.generate_patient(arrival_time=i * 5.0, seed=scenario_seed + i)
                # Bias towards ESI 3-4
                if np.random.random() < 0.7:
                    patient.esi_level = np.random.choice([3, 4])
                    patient.vitals = self._generate_vitals(patient.esi_level)
                    patient.acuity_score = self._calculate_acuity_score(patient.vitals, patient.esi_level)
                patients.append(patient)
        
        elif scenario_seed == 1:  # Mass casualty
            # 8 ESI-1/2 patients arriving together
            critical_patients = min(8, n_patients)
            for i in range(critical_patients):
                patient = self.generate_patient(arrival_time=0.0, seed=scenario_seed + i)
                patient.esi_level = np.random.choice([1, 2])
                patient.vitals = self._generate_vitals(patient.esi_level)
                patient.acuity_score = self._calculate_acuity_score(patient.vitals, patient.esi_level)
                patients.append(patient)
            
            # Add some lower acuity patients
            for i in range(critical_patients, n_patients):
                patient = self.generate_patient(arrival_time=i * 2.0, seed=scenario_seed + i)
                patients.append(patient)
        
        elif scenario_seed == 2:  # Silent deteriorator
            # One ESI-2 patient disguised as ESI-4
            deteriorator = self.generate_patient(arrival_time=0.0, seed=scenario_seed)
            deteriorator.esi_level = 2  # Actually critical
            deteriorator.vitals = self._generate_vitals(4)  # But looks stable
            deteriorator.acuity_score = 0.3  # Low apparent acuity
            deteriorator.deterioration_rate = 0.9  # Very high deterioration
            patients.append(deteriorator)
            
            # Add routine patients
            for i in range(1, n_patients):
                patient = self.generate_patient(arrival_time=i * 5.0, seed=scenario_seed + i)
                patients.append(patient)
        
        elif scenario_seed == 3:  # Resource crunch
            # Many patients needing oxygen/ventilation
            for i in range(n_patients):
                patient = self.generate_patient(arrival_time=i * 3.0, seed=scenario_seed + i)
                # Bias towards respiratory distress
                if np.random.random() < 0.6:
                    patient.vitals["spo2"] = np.random.uniform(70, 88)
                    patient.vitals["rr"] = np.random.uniform(25, 35)
                    patient.acuity_score = self._calculate_acuity_score(patient.vitals, patient.esi_level)
                patients.append(patient)
        
        else:  # Random scenarios 4-9
            for i in range(n_patients):
                patient = self.generate_patient(arrival_time=i * np.random.uniform(2, 8), 
                                               seed=scenario_seed * 100 + i)
                patients.append(patient)
        
        return patients
    
    def get_scenario_info(self, scenario_seed: int) -> Dict:
        """Get information about a scenario."""
        if scenario_seed not in self.scenarios:
            raise ValueError(f"Invalid scenario seed: {scenario_seed}")
        
        return self.scenarios[scenario_seed].copy()
