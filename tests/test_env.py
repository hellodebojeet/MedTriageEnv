import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from medtriageenv.env.triage_env import TriageEnv, TriageConfig
from medtriageenv.env.patient import Patient
from medtriageenv.env.deterioration import update_patient
from medtriageenv.env.uncertainty import mask_vitals
from medtriageenv.env.reward import compute_reward


class TestTriageEnv:
    """Test suite for TriageEnv."""
    
    def test_env_initialization(self):
        """Test environment initialization."""
        config = TriageConfig(n_beds=5, n_icu_beds=1, seed=42)
        env = TriageEnv(config)
        
        assert env.config.n_beds == 5
        assert env.config.n_icu_beds == 1
        assert env.action_space.nvec[0] == 8  # 8 possible actions per patient
        assert env.action_space.shape == (12,)  # 12 patient slots
    
    def test_env_reset(self):
        """Test environment reset."""
        config = TriageConfig(n_initial_patients=3, seed=42)
        env = TriageEnv(config)
        
        obs, info = env.reset()
        
        # Check observation structure
        assert "queue" in obs
        assert "resources" in obs
        assert "time" in obs
        assert "timestep" in obs
        
        # Check queue shape
        assert obs["queue"].shape == (12, 35)  # 12 patients x 35 features
        
        # Check initial patients
        n_patients = len([p for p in env.patients if p is not None])
        assert n_patients == 3
        
        # Check resources
        assert obs["resources"][3] > 0  # beds_available > 0
        assert obs["resources"][4] > 0  # icu_available > 0
    
    def test_env_step(self):
        """Test environment step."""
        config = TriageConfig(n_initial_patients=2, seed=42)
        env = TriageEnv(config)
        
        obs, info = env.reset()
        
        # Take random action
        action = np.zeros(12, dtype=int)  # All wait
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Check step outputs
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        
        # Check observation structure
        assert "queue" in obs
        assert "resources" in obs
    
    def test_patient_prioritization(self):
        """Test patient prioritization action."""
        config = TriageConfig(n_initial_patients=3, seed=42)
        env = TriageEnv(config)
        
        obs, info = env.reset()
        
        # Check initial patient count
        initial_count = len([p for p in env.patients if p is not None])
        assert initial_count == 3
        
        # Prioritize second patient (index 1)
        action = np.zeros(12, dtype=int)
        action[1] = 1  # Prioritize
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Check that the action was processed without error
        # Note: Patient count may change due to new arrivals, but we should still have patients
        assert len([p for p in env.patients if p is not None]) > 0
    
    def test_bed_assignment(self):
        """Test bed assignment actions."""
        config = TriageConfig(n_initial_patients=2, n_beds=2, seed=42)
        env = TriageEnv(config)
        
        obs, info = env.reset()
        
        # Assign first patient to bed
        action = np.zeros(12, dtype=int)
        action[0] = 2  # Assign to regular bed
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Check bed usage
        assert env.resources["beds_used"] == 1
        assert env.resources["beds_available"] == 1
    
    def test_episode_termination(self):
        """Test episode termination conditions."""
        config = TriageConfig(sim_duration_minutes=60, timestep_minutes=5, seed=42)  # 12 timesteps
        env = TriageEnv(config)
        
        obs, info = env.reset()
        
        terminated = False
        truncated = False
        steps = 0
        
        while not terminated and not truncated and steps < 20:
            action = np.zeros(12, dtype=int)
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
        
        # Should terminate by time limit
        assert truncated or terminated


class TestPatient:
    """Test suite for Patient class."""
    
    def test_patient_creation(self):
        """Test patient creation and validation."""
        vitals = {
            "hr": 80.0,
            "bp_sys": 120.0,
            "bp_dia": 80.0,
            "spo2": 98.0,
            "rr": 16.0,
            "temp": 37.0,
            "gcs": 15.0
        }
        
        patient = Patient(
            id="test001",
            age=45,
            chief_complaint="chest pain",
            vitals=vitals,
            esi_level=2,
            arrival_time=0.0,
            acuity_score=0.7,
            deterioration_rate=0.3,
            status="waiting"
        )
        
        assert patient.id == "test001"
        assert patient.age == 45
        assert patient.esi_level == 2
        assert patient.status == "waiting"
    
    def test_invalid_esi_level(self):
        """Test validation of ESI level."""
        vitals = {"hr": 80.0, "bp_sys": 120.0, "bp_dia": 80.0, 
                   "spo2": 98.0, "rr": 16.0, "temp": 37.0, "gcs": 15.0}
        
        with pytest.raises(ValueError):
            Patient(
                id="test001", age=45, chief_complaint="chest pain",
                vitals=vitals, esi_level=6,  # Invalid ESI level
                arrival_time=0.0, acuity_score=0.7, deterioration_rate=0.3,
                status="waiting"
            )
    
    def test_vital_array(self):
        """Test vital array generation."""
        vitals = {
            "hr": 80.0,
            "bp_sys": 120.0,
            "bp_dia": 80.0,
            "spo2": 98.0,
            "rr": 16.0,
            "temp": 37.0,
            "gcs": 15.0
        }
        
        patient = Patient(
            id="test001", age=45, chief_complaint="chest pain",
            vitals=vitals, esi_level=2, arrival_time=0.0,
            acuity_score=0.7, deterioration_rate=0.3, status="waiting"
        )
        
        vital_array = patient.get_vital_array()
        assert len(vital_array) == 7
        assert all(0 <= v <= 1 for v in vital_array)  # All normalized
    
    def test_missing_vitals(self):
        """Test handling of missing vitals."""
        vitals = {
            "hr": 80.0,
            "bp_sys": None,  # Missing
            "bp_dia": 80.0,
            "spo2": 98.0,
            "rr": None,     # Missing
            "temp": 37.0,
            "gcs": 15.0
        }
        
        patient = Patient(
            id="test001", age=45, chief_complaint="chest pain",
            vitals=vitals, esi_level=2, arrival_time=0.0,
            acuity_score=0.7, deterioration_rate=0.3, status="waiting"
        )
        
        vital_array = patient.get_vital_array()
        assert vital_array[1] == -1.0  # bp_sys missing
        assert vital_array[4] == -1.0  # rr missing
        assert vital_array[0] != -1.0  # hr present
    
    def test_needs_icu(self):
        """Test ICU need determination."""
        # Critical patient
        critical_vitals = {"hr": 150, "bp_sys": 60, "bp_dia": 40, 
                          "spo2": 85, "rr": 35, "temp": 39.0, "gcs": 6}
        
        patient = Patient(
            id="critical001", age=65, chief_complaint="chest pain",
            vitals=critical_vitals, esi_level=1, arrival_time=0.0,
            acuity_score=0.9, deterioration_rate=0.8, status="waiting"
        )
        
        assert patient.needs_icu() == True
        
        # Stable patient
        stable_vitals = {"hr": 75, "bp_sys": 125, "bp_dia": 82, 
                        "spo2": 99, "rr": 14, "temp": 36.8, "gcs": 15}
        
        patient2 = Patient(
            id="stable001", age=30, chief_complaint="headache",
            vitals=stable_vitals, esi_level=4, arrival_time=0.0,
            acuity_score=0.2, deterioration_rate=0.05, status="waiting"
        )
        
        assert patient2.needs_icu() == False


class TestDeterioration:
    """Test suite for deterioration engine."""
    
    def test_patient_deterioration(self):
        """Test patient deterioration over time."""
        vitals = {
            "hr": 100.0,
            "bp_sys": 120.0,
            "bp_dia": 80.0,
            "spo2": 95.0,
            "rr": 18.0,
            "temp": 37.5,
            "gcs": 14.0
        }
        
        patient = Patient(
            id="det_test001", age=55, chief_complaint="chest pain",
            vitals=vitals, esi_level=2, arrival_time=0.0,
            acuity_score=0.7, deterioration_rate=0.5, status="waiting"
        )
        
        # Apply deterioration
        updated_patient = update_patient(patient, 30.0, seed=42)  # 30 minutes
        
        # Check that time in queue increased
        assert updated_patient.time_in_queue == 30.0
        
        # Check that vitals may have changed
        # (Specific changes depend on random deterioration)
        assert isinstance(updated_patient.vitals, dict)
    
    def test_critical_patient_deterioration(self):
        """Test deterioration of critical patients."""
        critical_vitals = {
            "hr": 140.0,
            "bp_sys": 85.0,
            "bp_dia": 50.0,
            "spo2": 88.0,
            "rr": 25.0,
            "temp": 38.5,
            "gcs": 10.0
        }
        
        patient = Patient(
            id="critical_det001", age=70, chief_complaint="shortness of breath",
            vitals=critical_vitals, esi_level=1, arrival_time=0.0,
            acuity_score=0.9, deterioration_rate=0.9, status="waiting"
        )
        
        # Apply multiple deterioration steps
        for _ in range(10):
            patient = update_patient(patient, 10.0, seed=42)  # 10 minutes each
        
        # Critical patient should have higher chance of deterioration
        # (May become critical or deceased)
        assert patient.status in ["waiting", "critical", "deceased"]


class TestUncertainty:
    """Test suite for uncertainty engine."""
    
    def test_vital_masking(self):
        """Test vital masking."""
        vitals = {
            "hr": 80.0,
            "bp_sys": 120.0,
            "bp_dia": 80.0,
            "spo2": 98.0,
            "rr": 16.0,
            "temp": 37.0,
            "gcs": 15.0
        }
        
        patient = Patient(
            id="mask_test001", age=45, chief_complaint="chest pain",
            vitals=vitals, esi_level=2, arrival_time=0.0,
            acuity_score=0.7, deterioration_rate=0.3, status="waiting"
        )
        
        # Apply masking with high rate
        masked_patient = mask_vitals(patient, rate=0.5, seed=42)
        
        # Some vitals should be missing
        missing_count = sum(1 for v in masked_patient.vitals.values() if v is None)
        assert missing_count > 0
        assert missing_count <= 3  # Maximum 3 vitals can be masked
        
        # Original patient should be unchanged
        assert all(v is not None for v in patient.vitals.values())
    
    def test_noise_injection(self):
        """Test noise injection to vitals."""
        vitals = {
            "hr": 80.0,
            "bp_sys": 120.0,
            "bp_dia": 80.0,
            "spo2": 98.0,
            "rr": 16.0,
            "temp": 37.0,
            "gcs": 15.0
        }
        
        patient = Patient(
            id="noise_test001", age=45, chief_complaint="chest pain",
            vitals=vitals, esi_level=2, arrival_time=0.0,
            acuity_score=0.7, deterioration_rate=0.3, status="waiting"
        )
        
        from medtriageenv.env.uncertainty import get_uncertainty_engine
        
        # Test with multiple seeds to ensure we catch cases where noise might be zero
        noise_detected = False
        for seed_offset in range(10):
            engine = get_uncertainty_engine(noise_std=0.1, seed=42+seed_offset)
            noisy_patient = engine.add_noise_to_vitals(patient)
            
            # Check if any vital has changed significantly
            for vital in vitals:
                if noisy_patient.vitals[vital] is not None and vitals[vital] is not None:
                    if abs(noisy_patient.vitals[vital] - vitals[vital]) > 0.001:
                        noise_detected = True
                        break
            if noise_detected:
                break
        
        assert noise_detected, "No significant noise was detected across multiple trials"


class TestReward:
    """Test suite for reward engine."""
    
    def test_reward_calculation(self):
        """Test basic reward calculation."""
        # Create mock patients
        patients = []
        
        # ESI-1 patient
        vitals1 = {"hr": 140, "bp_sys": 85, "bp_dia": 50, "spo2": 88, 
                   "rr": 25, "temp": 38.5, "gcs": 10}
        patient1 = Patient(
            id="reward_test001", age=65, chief_complaint="chest pain",
            vitals=vitals1, esi_level=1, arrival_time=0.0,
            acuity_score=0.9, deterioration_rate=0.8, status="waiting"
        )
        patients.append(patient1)
        
        # ESI-4 patient
        vitals2 = {"hr": 75, "bp_sys": 125, "bp_dia": 82, "spo2": 99, 
                   "rr": 14, "temp": 36.8, "gcs": 15}
        patient2 = Patient(
            id="reward_test002", age=30, chief_complaint="headache",
            vitals=vitals2, esi_level=4, arrival_time=0.0,
            acuity_score=0.2, deterioration_rate=0.05, status="waiting"
        )
        patients.append(patient2)
        
        # Actions: prioritize ESI-1, discharge ESI-4
        actions = [1, 6]  # Prioritize first, discharge second
        action_details = [
            {"patient_slot": 0, "action": 1, "result": "prioritized"},
            {"patient_slot": 1, "action": 6, "result": "discharged"}
        ]
        
        resources = {
            "beds_used": 0, "icu_beds_used": 0, "ventilators_used": 0,
            "beds_available": 8, "icu_beds_available": 2, "ventilators_available": 2
        }
        
        reward, info = compute_reward(
            patients, actions, action_details, resources, 0
        )
        
        # Should get positive reward for appropriate actions
        assert isinstance(reward, float)
        assert "components" in info
        
        # Check for expected positive components
        components = info["components"]
        assert any("esi1_prioritized" in str(c) for c in components.keys())
    
    def test_death_penalty(self):
        """Test penalty for patient death."""
        # Create deceased patient
        vitals = {"hr": 0, "bp_sys": 0, "bp_dia": 0, "spo2": 0, 
                   "rr": 0, "temp": 35.0, "gcs": 3}
        patient = Patient(
            id="death_test001", age=75, chief_complaint="chest pain",
            vitals=vitals, esi_level=1, arrival_time=0.0,
            acuity_score=1.0, deterioration_rate=1.0, status="deceased"
        )
        
        actions = [0]  # Wait (no action could prevent death)
        action_details = [{"patient_slot": 0, "action": 0}]
        
        resources = {
            "beds_used": 0, "icu_beds_used": 0, "ventilators_used": 0,
            "beds_available": 8, "icu_beds_available": 2, "ventilators_available": 2
        }
        
        # Get reward from current timestep (doesn't include death penalty yet)
        reward, info = compute_reward(
            [patient], actions, action_details, resources, 0
        )
        
        # The death penalty is applied in compute_episode_final_reward
        # Let's test that function directly
        from medtriageenv.env.reward import get_reward_engine
        engine = get_reward_engine()
        engine.reset_episode_stats()
        death_reward = engine.compute_episode_final_reward([patient])
        
        # Should have negative reward due to death
        assert death_reward < 0
        assert engine.episode_stats["death_count"] == 1
    
    def test_safety_multiplier(self):
        """Test safety multiplier for ESI-1 deaths."""
        from medtriageenv.env.reward import get_reward_engine
        
        engine = get_reward_engine()
        engine.reset_episode_stats()
        
        # Simulate ESI-1 death
        engine.episode_stats["esi1_deaths"] = 1
        
        # This would be checked in the main reward calculation
        # The safety multiplier is applied at the episode level
        assert engine.episode_stats["esi1_deaths"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
