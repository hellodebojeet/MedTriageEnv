from dataclasses import dataclass, field
from typing import Dict, Optional, Literal
import numpy as np


@dataclass
class Patient:
    """Patient data model for emergency room triage simulation."""
    
    id: str
    age: int
    chief_complaint: str  # From fixed vocab of 20 ER complaints
    vitals: Dict[str, Optional[float]]  # hr, bp_sys, bp_dia, spo2, rr, temp, gcs
    esi_level: int  # 1-5, ground truth, hidden from agent
    arrival_time: float  # sim minutes
    acuity_score: float  # 0-1, derived from vitals, hidden from agent
    deterioration_rate: float  # hidden; how fast condition worsens
    status: Literal["waiting", "in_treatment", "admitted", "discharged", "critical", "deceased"]
    labs: Optional[Dict[str, float]] = field(default_factory=dict)  # optional, ordered on request
    time_in_queue: float = 0.0
    
    # Fixed vocabulary of 20 ER chief complaints
    CHIEF_COMPLAINTS = [
        "chest pain", "shortness of breath", "abdominal pain", "headache",
        "fever", "back pain", "nausea/vomiting", "dizziness", "weakness",
        "trauma", "laceration", "burn", "seizure", "overdose", "suicidal",
        "allergic reaction", "syncope", "palpitations", "cough", "urinary"
    ]
    
    def __post_init__(self):
        """Validate patient data after initialization."""
        if self.esi_level not in range(1, 6):
            raise ValueError(f"ESI level must be 1-5, got {self.esi_level}")
        if self.chief_complaint not in self.CHIEF_COMPLAINTS:
            raise ValueError(f"Chief complaint must be one of {self.CHIEF_COMPLAINTS}")
        if not 0 <= self.acuity_score <= 1:
            raise ValueError(f"Acuity score must be 0-1, got {self.acuity_score}")
        if not 0 <= self.deterioration_rate <= 1:
            raise ValueError(f"Deterioration rate must be 0-1, got {self.deterioration_rate}")
    
    def get_vital_array(self) -> np.ndarray:
        """Return normalized vitals as numpy array, -1 for missing."""
        vital_keys = ["hr", "bp_sys", "bp_dia", "spo2", "rr", "temp", "gcs"]
        vital_ranges = {
            "hr": (40, 180),      # heart rate
            "bp_sys": (70, 200),  # systolic BP
            "bp_dia": (40, 120),  # diastolic BP
            "spo2": (70, 100),    # oxygen saturation
            "rr": (8, 30),        # respiratory rate
            "temp": (35.0, 42.0), # temperature
            "gcs": (3, 15)        # Glasgow Coma Scale
        }
        
        normalized = []
        for key in vital_keys:
            if key in self.vitals and self.vitals[key] is not None:
                min_val, max_val = vital_ranges[key]
                normalized_val = (self.vitals[key] - min_val) / (max_val - min_val)
                normalized.append(normalized_val)
            else:
                normalized.append(-1.0)  # Missing vital
        
        return np.array(normalized, dtype=np.float32)
    
    def get_complaint_one_hot(self) -> np.ndarray:
        """Return one-hot encoding of chief complaint."""
        one_hot = np.zeros(len(self.CHIEF_COMPLAINTS), dtype=np.float32)
        idx = self.CHIEF_COMPLAINTS.index(self.chief_complaint)
        one_hot[idx] = 1.0
        return one_hot
    
    def get_status_encoding(self) -> np.ndarray:
        """Return one-hot encoding of patient status."""
        statuses = ["waiting", "in_treatment", "admitted", "discharged", "critical", "deceased"]
        one_hot = np.zeros(len(statuses), dtype=np.float32)
        idx = statuses.index(self.status)
        one_hot[idx] = 1.0
        return one_hot
    
    def is_critical(self) -> bool:
        """Check if patient is in critical condition."""
        return self.status == "critical" or self.esi_level == 1
    
    def is_stable(self) -> bool:
        """Check if patient is stable for discharge."""
        return self.esi_level >= 4 and self.status == "waiting"
    
    def needs_icu(self) -> bool:
        """Check if patient needs ICU based on vitals and ESI."""
        if self.esi_level == 1:
            return True
        
        # Check vitals for ICU criteria
        vitals = self.vitals
        hr = vitals.get("hr")
        spo2 = vitals.get("spo2")
        gcs = vitals.get("gcs")
        
        if hr is not None and (hr > 130 or hr < 40):
            return True
        if spo2 is not None and spo2 < 90:
            return True
        if gcs is not None and gcs < 8:
            return True
            
        return False
    
    def needs_ventilator(self) -> bool:
        """Check if patient needs ventilator support."""
        vitals = self.vitals
        spo2 = vitals.get("spo2")
        rr = vitals.get("rr")
        gcs = vitals.get("gcs")
        
        return ((spo2 is not None and spo2 < 85) or 
                (rr is not None and rr > 30) or 
                (gcs is not None and gcs < 8))
    
    def copy(self) -> 'Patient':
        """Create a deep copy of the patient."""
        return Patient(
            id=self.id,
            age=self.age,
            chief_complaint=self.chief_complaint,
            vitals=self.vitals.copy(),
            esi_level=self.esi_level,
            arrival_time=self.arrival_time,
            acuity_score=self.acuity_score,
            deterioration_rate=self.deterioration_rate,
            status=self.status,
            labs=self.labs.copy() if self.labs else {},
            time_in_queue=self.time_in_queue
        )
