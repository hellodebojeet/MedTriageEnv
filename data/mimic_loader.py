import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import os

from env.patient import Patient


class MIMICLoader:
    """Loads and processes MIMIC-III data for patient generation."""
    
    def __init__(self, data_dir: str = "/data/mimic/", seed: Optional[int] = None):
        """
        Initialize MIMIC data loader.
        
        Args:
            data_dir: Directory containing MIMIC-III CSV files
            seed: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
        
        # Check if MIMIC data is available
        self.has_mimic_data = self._check_mimic_availability()
        
        # Cache for loaded data
        self.admissions_data = None
        self.patients_data = None
        self.chartevents_data = None
        self.diagnoses_data = None
        
        if self.has_mimic_data:
            self._load_mimic_data()
    
    def _check_mimic_availability(self) -> bool:
        """Check if MIMIC-III data files are available."""
        required_files = [
            "ADMISSIONS.csv",
            "PATIENTS.csv", 
            "CHARTEVENTS.csv",
            "DIAGNOSES_ICD.csv"
        ]
        
        for file in required_files:
            if not (self.data_dir / file).exists():
                return False
        
        return True
    
    def _load_mimic_data(self):
        """Load MIMIC-III data files."""
        try:
            # Load admissions data
            self.admissions_data = pd.read_csv(self.data_dir / "ADMISSIONS.csv")
            
            # Load patients data
            self.patients_data = pd.read_csv(self.data_dir / "PATIENTS.csv")
            
            # Load chart events (vitals) - sample for performance
            chartevents_path = self.data_dir / "CHARTEVENTS.csv"
            if chartevents_path.exists():
                # Load a sample of chart events for performance
                self.chartevents_data = pd.read_csv(
                    chartevents_path, 
                    nrows=100000,  # Limit for performance
                    usecols=['SUBJECT_ID', 'HADM_ID', 'ITEMID', 'VALUENUM', 'CHARTTIME']
                )
            
            # Load diagnoses
            self.diagnoses_data = pd.read_csv(self.data_dir / "DIAGNOSES_ICD.csv")
            
        except Exception as e:
            print(f"Warning: Failed to load MIMIC data: {e}")
            self.has_mimic_data = False
    
    def extract_triage_patients(self, n_patients: int = 1000) -> List[Dict]:
        """
        Extract triage-relevant patients from MIMIC data.
        
        Args:
            n_patients: Maximum number of patients to extract
            
        Returns:
            List of patient dictionaries
        """
        if not self.has_mimic_data:
            return []
        
        patients = []
        
        try:
            # Merge admissions and patients data
            merged = self.admissions_data.merge(
                self.patients_data, 
                on='SUBJECT_ID', 
                how='inner'
            )
            
            # Filter for emergency admissions
            emergency_admissions = merged[
                merged['ADMISSION_LOCATION'].str.contains('EMERGENCY', na=False)
            ].head(n_patients)
            
            for _, row in emergency_admissions.iterrows():
                patient_dict = self._extract_patient_data(row)
                if patient_dict:
                    patients.append(patient_dict)
        
        except Exception as e:
            print(f"Warning: Error extracting patients: {e}")
        
        return patients
    
    def _extract_patient_data(self, row) -> Optional[Dict]:
        """Extract patient data from a MIMIC row."""
        try:
            # Calculate age
            dob = pd.to_datetime(row['DOB'])
            admittime = pd.to_datetime(row['ADMITTIME'])
            age = (admittime - dob).days / 365.25
            
            # Map admission type to chief complaint
            chief_complaint = self._map_diagnosis_to_complaint(row)
            
            # Get initial vitals
            vitals = self._extract_initial_vitals(row['SUBJECT_ID'], row['HADM_ID'])
            
            # Estimate ESI level
            esi_level = self._estimate_esi_level(vitals, age, chief_complaint)
            
            return {
                'subject_id': row['SUBJECT_ID'],
                'hadm_id': row['HADM_ID'],
                'age': int(age),
                'chief_complaint': chief_complaint,
                'vitals': vitals,
                'esi_level': esi_level,
                'admission_time': row['ADMITTIME']
            }
        
        except Exception as e:
            print(f"Warning: Error extracting patient data: {e}")
            return None
    
    def _map_diagnosis_to_complaint(self, row) -> str:
        """Map ICD diagnosis codes to chief complaints."""
        # This is a simplified mapping - in practice, you'd use a more comprehensive system
        diagnosis_icd9 = row.get('DIAGNOSIS', '')
        
        # Simple keyword mapping
        diagnosis_lower = str(diagnosis_icd9).lower()
        
        if 'chest' in diagnosis_lower or 'heart' in diagnosis_lower:
            return 'chest pain'
        elif 'breath' in diagnosis_lower or 'respiratory' in diagnosis_lower:
            return 'shortness of breath'
        elif 'abdomen' in diagnosis_lower or 'stomach' in diagnosis_lower:
            return 'abdominal pain'
        elif 'head' in diagnosis_lower or 'migraine' in diagnosis_lower:
            return 'headache'
        elif 'fever' in diagnosis_lower or 'infection' in diagnosis_lower:
            return 'fever'
        elif 'back' in diagnosis_lower:
            return 'back pain'
        elif 'nausea' in diagnosis_lower or 'vomit' in diagnosis_lower:
            return 'nausea/vomiting'
        elif 'dizziness' in diagnosis_lower or 'vertigo' in diagnosis_lower:
            return 'dizziness'
        elif 'weakness' in diagnosis_lower or 'fatigue' in diagnosis_lower:
            return 'weakness'
        elif 'trauma' in diagnosis_lower or 'injury' in diagnosis_lower:
            return 'trauma'
        elif 'seizure' in diagnosis_lower:
            return 'seizure'
        elif 'overdose' in diagnosis_lower or 'poison' in diagnosis_lower:
            return 'overdose'
        elif 'suicid' in diagnosis_lower:
            return 'suicidal'
        else:
            # Default to a common complaint
            return 'abdominal pain'
    
    def _extract_initial_vitals(self, subject_id: int, hadm_id: int) -> Dict[str, float]:
        """Extract initial vitals for a patient."""
        if self.chartevents_data is None:
            return self._generate_default_vitals()
        
        try:
            # Filter for this patient's admission
            patient_vitals = self.chartevents_data[
                (self.chartevents_data['SUBJECT_ID'] == subject_id) &
                (self.chartevents_data['HADM_ID'] == hadm_id)
            ]
            
            # Get earliest measurements
            earliest_time = patient_vitals['CHARTTIME'].min()
            initial_vitals = patient_vitals[
                patient_vitals['CHARTTIME'] == earliest_time
            ]
            
            vitals = {}
            
            # Map ITEMIDs to vital signs (simplified mapping)
            vital_mappings = {
                220045: 'hr',        # Heart Rate
                220052: 'bp_sys',    # Arterial BP Systolic
                220053: 'bp_dia',    # Arterial BP Diastolic
                220277: 'spo2',      # O2 saturation
                220210: 'rr',        # Respiratory Rate
                223761: 'temp',      # Temperature
                198: 'gcs'           # Glasgow Coma Scale
            }
            
            for itemid, vital_name in vital_mappings.items():
                vital_data = initial_vitals[initial_vitals['ITEMID'] == itemid]
                if not vital_data.empty:
                    value = vital_data['VALUENUM'].iloc[0]
                    if pd.notna(value):
                        vitals[vital_name] = float(value)
            
            # Fill missing vitals with defaults
            default_vitals = self._generate_default_vitals()
            for vital in default_vitals:
                if vital not in vitals:
                    vitals[vital] = default_vitals[vital]
            
            return vitals
        
        except Exception as e:
            print(f"Warning: Error extracting vitals: {e}")
            return self._generate_default_vitals()
    
    def _generate_default_vitals(self) -> Dict[str, float]:
        """Generate default normal vitals."""
        return {
            'hr': 80.0,
            'bp_sys': 120.0,
            'bp_dia': 80.0,
            'spo2': 98.0,
            'rr': 16.0,
            'temp': 37.0,
            'gcs': 15.0
        }
    
    def _estimate_esi_level(self, vitals: Dict[str, float], age: int, complaint: str) -> int:
        """Estimate ESI level from vitals and demographics."""
        esi_score = 3  # Default to medium priority
        
        # Critical vital signs
        if (vitals.get('hr', 80) > 140 or vitals.get('hr', 80) < 50 or
            vitals.get('bp_sys', 120) < 80 or
            vitals.get('spo2', 98) < 85 or
            vitals.get('gcs', 15) < 8):
            esi_score = 1
        
        # High priority indicators
        elif (vitals.get('hr', 80) > 120 or vitals.get('hr', 80) < 60 or
              vitals.get('spo2', 98) < 90 or
              vitals.get('gcs', 15) < 13 or
              age > 75):
            esi_score = 2
        
        # Low priority indicators
        elif (vitals.get('hr', 80) < 100 and
              vitals.get('bp_sys', 120) > 110 and
              vitals.get('spo2', 98) > 95 and
              age < 50):
            esi_score = 4
        
        # Non-urgent indicators
        elif (vitals.get('hr', 80) < 90 and
              vitals.get('bp_sys', 120) > 110 and
              vitals.get('spo2', 98) > 98 and
              age < 40):
            esi_score = 5
        
        # Adjust based on complaint
        high_risk_complaints = ['chest pain', 'shortness of breath', 'trauma', 
                               'seizure', 'overdose', 'suicidal']
        low_risk_complaints = ['back pain', 'headache', 'urinary']
        
        if complaint in high_risk_complaints:
            esi_score = min(esi_score, 2)
        elif complaint in low_risk_complaints:
            esi_score = max(esi_score, 4)
        
        return max(1, min(5, esi_score))
    
    def create_patient_from_mimic(self, mimic_data: Dict, arrival_time: float = 0.0) -> Patient:
        """
        Create a Patient object from MIMIC data.
        
        Args:
            mimic_data: Patient data from MIMIC
            arrival_time: Arrival time in simulation
            
        Returns:
            Patient object
        """
        # Calculate acuity score
        acuity_score = self._calculate_acuity_from_vitals(mimic_data['vitals'])
        
        # Estimate deterioration rate
        deterioration_rate = self._estimate_deterioration_rate(
            mimic_data['esi_level'], 
            mimic_data['vitals']
        )
        
        return Patient(
            id=f"MIMIC_{mimic_data['subject_id']}_{mimic_data['hadm_id']}",
            age=mimic_data['age'],
            chief_complaint=mimic_data['chief_complaint'],
            vitals=mimic_data['vitals'],
            esi_level=mimic_data['esi_level'],
            arrival_time=arrival_time,
            acuity_score=acuity_score,
            deterioration_rate=deterioration_rate,
            status="waiting",
            labs={},
            time_in_queue=0.0
        )
    
    def _calculate_acuity_from_vitals(self, vitals: Dict[str, float]) -> float:
        """Calculate acuity score from vitals."""
        # Normalize vital signs and combine
        hr_score = 0.0
        if vitals.get('hr', 80) > 140 or vitals.get('hr', 80) < 50:
            hr_score = 1.0
        elif vitals.get('hr', 80) > 120 or vitals.get('hr', 80) < 60:
            hr_score = 0.5
        
        bp_score = 0.0
        if vitals.get('bp_sys', 120) < 80:
            bp_score = 1.0
        elif vitals.get('bp_sys', 120) < 90:
            bp_score = 0.5
        
        spo2_score = 0.0
        if vitals.get('spo2', 98) < 85:
            spo2_score = 1.0
        elif vitals.get('spo2', 98) < 90:
            spo2_score = 0.5
        
        gcs_score = 0.0
        if vitals.get('gcs', 15) < 8:
            gcs_score = 1.0
        elif vitals.get('gcs', 15) < 13:
            gcs_score = 0.5
        
        # Combine scores
        acuity = (hr_score + bp_score + spo2_score + gcs_score) / 4.0
        return np.clip(acuity, 0.0, 1.0)
    
    def _estimate_deterioration_rate(self, esi_level: int, vitals: Dict[str, float]) -> float:
        """Estimate deterioration rate from ESI and vitals."""
        base_rates = {1: 0.8, 2: 0.5, 3: 0.2, 4: 0.05, 5: 0.01}
        base_rate = base_rates.get(esi_level, 0.2)
        
        # Adjust based on vitals
        hr = vitals.get('hr', 80)
        if hr > 130 or hr < 50:
            base_rate += 0.2
        
        spo2 = vitals.get('spo2', 98)
        if spo2 < 90:
            base_rate += 0.3
        
        gcs = vitals.get('gcs', 15)
        if gcs < 13:
            base_rate += 0.2
        
        return np.clip(base_rate, 0.0, 1.0)
    
    def is_available(self) -> bool:
        """Check if MIMIC data is available."""
        return self.has_mimic_data
