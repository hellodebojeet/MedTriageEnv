import numpy as np
from typing import Dict, Optional, Tuple
from .patient import Patient


class UncertaintyEngine:
    """Handles missing data and noise injection for realistic ER simulation."""
    
    def __init__(self, missingness_rate: float = 0.25, noise_std: float = 0.05, seed: int = None):
        """
        Initialize uncertainty engine.
        
        Args:
            missingness_rate: Probability of vital being missing (default 0.25)
            noise_std: Standard deviation for Gaussian noise as fraction of normal range
            seed: Random seed for reproducibility
        """
        self.missingness_rate = missingness_rate
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        
        # Normal ranges for each vital (min, max)
        self.vital_ranges = {
            "hr": (40, 180),      # heart rate
            "bp_sys": (70, 200),  # systolic BP
            "bp_dia": (40, 120),  # diastolic BP
            "spo2": (70, 100),    # oxygen saturation
            "rr": (8, 30),        # respiratory rate
            "temp": (35.0, 42.0), # temperature
            "gcs": (3, 15)        # Glasgow Coma Scale
        }
        
        # Lab result processing time (in timesteps)
        self.lab_processing_time = 2  # 2 timesteps = 10 minutes
        
        # Pending lab orders
        self.pending_labs = {}  # patient_id -> {lab_name: timestep_ordered}
    
    def mask_vitals(self, patient: Patient, rate: float = None) -> Patient:
        """
        Apply missing data masking to patient vitals.
        
        Args:
            patient: Patient to apply masking to
            rate: Override missingness rate (optional)
            
        Returns:
            Patient with masked vitals
        """
        if rate is None:
            rate = self.missingness_rate
        
        # Create a copy to avoid modifying original
        masked_patient = patient.copy()
        
        # Determine how many vitals to mask (0-3)
        max_missing = 3
        n_missing = min(max_missing, self.rng.binomial(len(patient.vitals), rate))
        
        if n_missing > 0:
            vital_keys = list(patient.vitals.keys())
            missing_vitals = self.rng.choice(vital_keys, n_missing, replace=False)
            
            for vital in missing_vitals:
                masked_patient.vitals[vital] = None
        
        return masked_patient
    
    def add_noise_to_vitals(self, patient: Patient, std_factor: float = None) -> Patient:
        """
        Add Gaussian noise to numeric vitals.
        
        Args:
            patient: Patient to add noise to
            std_factor: Override noise standard deviation factor
            
        Returns:
            Patient with noisy vitals
        """
        if std_factor is None:
            std_factor = self.noise_std
        
        # Create a copy to avoid modifying original
        noisy_patient = patient.copy()
        
        for vital, value in patient.vitals.items():
            if value is not None and vital in self.vital_ranges:
                min_val, max_val = self.vital_ranges[vital]
                range_width = max_val - min_val
                noise_std = range_width * std_factor
                
                # Add Gaussian noise
                noise = self.rng.normal(0, noise_std)
                noisy_value = value + noise
                
                # Clamp to valid range
                noisy_patient.vitals[vital] = np.clip(noisy_value, min_val, max_val)
        
        return noisy_patient
    
    def order_labs(self, patient: Patient, lab_names: list = None) -> Tuple[Patient, Dict[str, int]]:
        """
        Order lab tests for a patient.
        
        Args:
            patient: Patient to order labs for
            lab_names: List of lab names to order (default: basic metabolic panel)
            
        Returns:
            Tuple of (updated patient, dict of lab_name -> processing_time_remaining)
        """
        if lab_names is None:
            lab_names = ["cbc", "bmp", "lactate", "troponin"]
        
        # Create a copy to avoid modifying original
        updated_patient = patient.copy()
        
        # Initialize pending labs for this patient if not exists
        if patient.id not in self.pending_labs:
            self.pending_labs[patient.id] = {}
        
        # Order labs
        processing_times = {}
        current_timestep = getattr(self, 'current_timestep', 0)
        
        for lab_name in lab_names:
            if lab_name not in self.pending_labs[patient.id]:
                self.pending_labs[patient.id][lab_name] = current_timestep
                processing_times[lab_name] = self.lab_processing_time
        
        return updated_patient, processing_times
    
    def process_pending_labs(self, current_timestep: int) -> Dict[str, Dict[str, float]]:
        """
        Process pending lab orders and return completed results.
        
        Args:
            current_timestep: Current simulation timestep
            
        Returns:
            Dict of patient_id -> {lab_name: result_value}
        """
        completed_labs = {}
        
        for patient_id, lab_orders in list(self.pending_labs.items()):
            for lab_name, order_timestep in list(lab_orders.items()):
                time_elapsed = current_timestep - order_timestep
                
                if time_elapsed >= self.lab_processing_time:
                    # Lab is ready, generate result
                    if patient_id not in completed_labs:
                        completed_labs[patient_id] = {}
                    
                    # Generate realistic lab values with some noise
                    result = self._generate_lab_result(lab_name)
                    completed_labs[patient_id][lab_name] = result
                    
                    # Remove from pending
                    del lab_orders[lab_name]
            
            # Clean up empty patient entries
            if not lab_orders:
                del self.pending_labs[patient_id]
        
        return completed_labs
    
    def _generate_lab_result(self, lab_name: str) -> float:
        """Generate realistic lab result values."""
        lab_ranges = {
            "cbc": {"wbc": (4.0, 11.0), "hgb": (12.0, 16.0), "plt": (150, 450)},
            "bmp": {"na": (135, 145), "k": (3.5, 5.0), "cr": (0.6, 1.2), "glu": (70, 100)},
            "lactate": (0.5, 4.0),
            "troponin": (0.0, 0.04)
        }
        
        if lab_name == "cbc":
            # Return average of CBC components
            wbc = self.rng.uniform(*lab_ranges["cbc"]["wbc"])
            hgb = self.rng.uniform(*lab_ranges["cbc"]["hgb"])
            plt = self.rng.uniform(*lab_ranges["cbc"]["plt"])
            return (wbc + hgb/10 + plt/100) / 3  # Normalized average
            
        elif lab_name == "bmp":
            # Return average of BMP components
            na = self.rng.uniform(*lab_ranges["bmp"]["na"])
            k = self.rng.uniform(*lab_ranges["bmp"]["k"])
            cr = self.rng.uniform(*lab_ranges["bmp"]["cr"])
            glu = self.rng.uniform(*lab_ranges["bmp"]["glu"])
            return (na/100 + k*20 + cr*100 + glu/10) / 4  # Normalized average
            
        elif lab_name in ["lactate", "troponin"]:
            return self.rng.uniform(*lab_ranges[lab_name])
        
        else:
            # Default value for unknown labs
            return self.rng.uniform(0, 10)
    
    def apply_uncertainty(self, patient: Patient, current_timestep: int = 0) -> Patient:
        """
        Apply all uncertainty layers to a patient.
        
        Args:
            patient: Patient to apply uncertainty to
            current_timestep: Current simulation timestep
            
        Returns:
            Patient with uncertainty applied
        """
        # Apply missing data masking
        patient = self.mask_vitals(patient)
        
        # Add noise to vitals
        patient = self.add_noise_to_vitals(patient)
        
        # Update current timestep for lab processing
        self.current_timestep = current_timestep
        
        return patient
    
    def get_noisy_acuity_hint(self, patient: Patient) -> float:
        """
        Generate a noisy acuity hint for the agent (not ground truth).
        
        Args:
            patient: Patient to generate hint for
            
        Returns:
            Noisy acuity score (0-1)
        """
        # Start with true acuity score
        hint = patient.acuity_score
        
        # Add noise based on missing vitals
        missing_count = sum(1 for v in patient.vitals.values() if v is None)
        noise_factor = 0.1 * missing_count  # More missing = more uncertainty
        
        # Add Gaussian noise
        noise = self.rng.normal(0, noise_factor)
        hint = hint + noise
        
        # Add bias based on chief complaint
        complaint_biases = {
            "chest pain": 0.1, "shortness of breath": 0.15, "trauma": 0.2,
            "seizure": 0.12, "overdose": 0.18, "suicidal": 0.1
        }
        
        if patient.chief_complaint in complaint_biases:
            hint += complaint_biases[patient.chief_complaint]
        
        # Clamp to valid range
        return np.clip(hint, 0.0, 1.0)


# Global uncertainty engine instance
_uncertainty_engine = None


def get_uncertainty_engine(missingness_rate: float = 0.25, noise_std: float = 0.05, seed: int = None) -> UncertaintyEngine:
    """Get or create the global uncertainty engine."""
    global _uncertainty_engine
    if _uncertainty_engine is None:
        _uncertainty_engine = UncertaintyEngine(missingness_rate, noise_std, seed)
    return _uncertainty_engine


def mask_vitals(patient: Patient, rate: float = 0.25, seed: int = None) -> Patient:
    """
    Apply missing data masking to patient vitals.
    
    Args:
        patient: Patient to apply masking to
        rate: Missingness rate (default 0.25)
        seed: Optional random seed for reproducibility
        
    Returns:
        Patient with masked vitals
    """
    engine = get_uncertainty_engine(rate, seed=seed)
    return engine.mask_vitals(patient, rate)
