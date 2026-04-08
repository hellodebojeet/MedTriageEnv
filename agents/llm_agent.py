import json
import numpy as np
import random
from typing import Dict, List, Optional, Any
from gymnasium import spaces

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class LLMAgent:
    """
    LLM-based agent that uses GPT-4o/Claude for triage decisions.
    
    This agent converts the environment observation to natural language,
    queries an LLM with chain-of-thought prompting, and parses the response
    into discrete actions.
    """
    
    def __init__(self, 
                 action_space: spaces.MultiDiscrete,
                 model_name: str = "gpt-4o",
                 api_key: Optional[str] = None,
                 api_base: Optional[str] = None,
                 seed: Optional[int] = None):
        """
        Initialize LLM agent.
        
        Args:
            action_space: Gym action space (MultiDiscrete)
            model_name: Name of the LLM model to use
            api_key: OpenAI API key (if None, uses OPENAI_API_KEY env var)
            api_base: Custom API base URL (for Claude API compatibility)
            seed: Random seed for reproducibility
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package is required for LLMAgent. Install with: pip install openai")
        
        self.action_space = action_space
        self.model_name = model_name
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        
        # Initialize OpenAI client
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=api_base
        )
        
        # Statistics tracking
        self.stats = {
            "total_actions": 0,
            "action_counts": [0] * 8,
            "episodes": 0,
            "llm_calls": 0,
            "failed_calls": 0,
            "reasoning_traces": []
        }
        
        # Action descriptions for prompting
        self.action_descriptions = {
            0: "WAIT - Take no action for this patient",
            1: "PRIORITIZE - Move patient to front of queue",
            2: "ASSIGN_BED - Assign patient to regular hospital bed",
            3: "ASSIGN_ICU - Assign patient to ICU bed",
            4: "ASSIGN_VENTILATOR - Assign ventilator to patient",
            5: "ORDER_LABS - Order laboratory tests for patient",
            6: "DISCHARGE - Discharge patient from ER",
            7: "RECHECK - Request recheck of patient vitals"
        }
        
        # Chief complaint names
        self.complaint_names = [
            "chest pain", "shortness of breath", "abdominal pain", "headache",
            "fever", "back pain", "nausea/vomiting", "dizziness", "weakness",
            "trauma", "laceration", "burn", "seizure", "overdose", "suicidal",
            "allergic reaction", "syncope", "palpitations", "cough", "urinary"
        ]
    
    def select_action(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        Select actions using LLM reasoning.
        
        Args:
            observation: Current environment observation
            
        Returns:
            Array of actions (one per patient slot)
        """
        # Convert observation to natural language
        prompt = self._create_prompt(observation)
        
        # Query LLM
        try:
            response = self._query_llm(prompt)
            actions = self._parse_llm_response(response)
            
            # Validate actions
            actions = self._validate_actions(actions, observation)
            
        except Exception as e:
            print(f"LLM call failed: {e}")
            # Fallback to wait actions
            actions = np.zeros(len(observation["queue"]), dtype=int)
            self.stats["failed_calls"] += 1
        
        # Update statistics
        for action in actions:
            self.stats["action_counts"][action] += 1
        self.stats["total_actions"] += len(actions)
        
        return actions
    
    def _create_prompt(self, observation: Dict[str, Any]) -> str:
        """Create natural language prompt from observation."""
        n_patients = len(observation["queue"])
        resources = observation["resources"]
        current_time = observation["time"][0] * 480  # Convert to minutes
        timestep = observation["timestep"]
        
        prompt = f"""You are an expert emergency room triage nurse with 20 years of experience. Your job is to make critical decisions about patient care in a busy emergency department.

CURRENT SITUATION:
- Simulation Time: {current_time:.1f} minutes into shift
- Timestep: {timestep}

RESOURCE STATUS:
- Regular Beds Available: {resources[3]:.1f} of {resources[0] + resources[3]:.1f} total
- ICU Beds Available: {resources[4]:.1f} of {resources[1] + resources[4]:.1f} total  
- Ventilators Available: {resources[5]:.1f} of {resources[2] + resources[5]:.1f} total

PATIENT QUEUE:
"""
        
        # Add patient information
        for i in range(n_patients):
            patient_features = observation["queue"][i]
            
            if np.all(patient_features == 0):
                continue  # No patient in this slot
            
            # Extract patient information
            vitals = patient_features[:7]
            complaint_idx = np.argmax(patient_features[7:27])
            time_in_queue = patient_features[27] * 480
            status_idx = np.argmax(patient_features[28:34])
            acuity_hint = patient_features[34]
            
            # Map to readable format
            vital_names = ["HR", "BP_Sys", "BP_Dia", "SpO2", "RR", "Temp", "GCS"]
            vital_values = []
            for j, (name, val) in enumerate(zip(vital_names, vitals)):
                if val == -1:
                    vital_values.append(f"{name}: ???")
                else:
                    if name == "Temp":
                        vital_values.append(f"{name}: {val:.1f}°F")
                    elif name in ["HR", "BP_Sys", "BP_Dia", "SpO2", "RR"]:
                        vital_values.append(f"{name}: {val:.0f}")
                    else:  # GCS
                        vital_values.append(f"{name}: {int(val)}")
            
            chief_complaint = self.complaint_names[complaint_idx]
            status_names = ["waiting", "in_treatment", "admitted", "discharged", "critical", "deceased"]
            status = status_names[status_idx]
            
            # Estimate ESI from vitals and acuity
            estimated_esi = self._estimate_esi_from_features(vitals, acuity_hint)
            
            prompt += f"""
Patient {i+1} (Slot {i}):
- Chief Complaint: {chief_complaint}
- Estimated ESI Level: {estimated_esi}
- Status: {status}
- Time in Queue: {time_in_queue:.1f} minutes
- Vitals: {', '.join(vital_values)}
- Acuity Score: {acuity_hint:.2f} (0=low, 1=high)
"""
        
        prompt += f"""
AVAILABLE ACTIONS FOR EACH PATIENT:
0. WAIT - Take no action
1. PRIORITIZE - Move patient to front of queue
2. ASSIGN_BED - Assign to regular hospital bed
3. ASSIGN_ICU - Assign to ICU bed (for critical patients)
4. ASSIGN_VENTILATOR - Assign ventilator (for respiratory failure)
5. ORDER_LABS - Order laboratory tests
6. DISCHARGE - Send patient home (only if stable and low acuity)
7. RECHECK - Request immediate vital signs recheck

CRITICAL TRIAGE PRINCIPLES:
1. NEVER miss ESI-1 (immediate) patients - they can die quickly
2. ESI-2 patients should be seen within 15 minutes
3. ICU beds are scarce - reserve for truly critical patients
4. Ventilators are extremely limited - only for respiratory failure
5. Always consider resource constraints
6. Order labs when vitals are missing or concerning
7. Discharge only stable ESI-4/5 patients

REASONING PROCESS:
For each patient, I will:
1. Assess their estimated severity (ESI level)
2. Check their time waiting (longer wait = higher priority)
3. Evaluate vital signs for red flags
4. Consider resource availability
5. Make the most appropriate action

DECISION FORMAT:
Return your response as JSON:
{{
  "reasoning": "Brief step-by-step reasoning for your decisions",
  "actions": [
    {{"patient_slot": 0, "action": 0, "explanation": "Why this action"}},
    {{"patient_slot": 1, "action": 0, "explanation": "Why this action"}},
    ...
  ]
}}

Patient slots start at 0. Only include actions for slots with patients.
"""
        
        return prompt
    
    def _query_llm(self, prompt: str) -> str:
        """Query the LLM with the prompt."""
        self.stats["llm_calls"] += 1
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert ER triage nurse making critical patient care decisions. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.1
            )
            
            response_text = response.choices[0].message.content
            self.stats["reasoning_traces"].append(response_text)
            
            return response_text
            
        except Exception as e:
            print(f"LLM API error: {e}")
            raise e
    
    def _parse_llm_response(self, response: str) -> np.ndarray:
        """Parse LLM response into action array."""
        try:
            # Extract JSON from response
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            
            if json_start == -1 or json_end == 0:
                raise ValueError("No JSON found in response")
            
            json_str = response[json_start:json_end]
            data = json.loads(json_str)
            
            # Extract actions
            actions_data = data.get("actions", [])
            actions = np.zeros(12, dtype=int)  # Default to wait for all slots
            
            for action_item in actions_data:
                slot = action_item.get("patient_slot", 0)
                action = action_item.get("action", 0)
                
                if 0 <= slot < 12 and 0 <= action <= 7:
                    actions[slot] = action
            
            return actions
            
        except Exception as e:
            print(f"Failed to parse LLM response: {e}")
            print(f"Response was: {response}")
            raise e
    
    def _validate_actions(self, actions: np.ndarray, observation: Dict[str, Any]) -> np.ndarray:
        """Validate and correct actions based on resource constraints."""
        resources = observation["resources"]
        n_patients = len(observation["queue"])
        validated_actions = actions.copy()
        
        # Track resource usage
        beds_used = 0
        icu_used = 0
        vents_used = 0
        
        # Process in order of patient slots
        for i in range(min(n_patients, len(actions))):
            action = actions[i]
            patient_features = observation["queue"][i]
            
            # Skip empty slots
            if np.all(patient_features == 0):
                validated_actions[i] = 0
                continue
            
            # Check resource constraints
            if action == 2:  # Regular bed
                if beds_used >= resources[3]:
                    validated_actions[i] = 0  # Change to wait
                else:
                    beds_used += 1
            
            elif action == 3:  # ICU bed
                if icu_used >= resources[4]:
                    validated_actions[i] = 0  # Change to wait
                else:
                    icu_used += 1
            
            elif action == 4:  # Ventilator
                if vents_used >= resources[5]:
                    validated_actions[i] = 0  # Change to wait
                else:
                    vents_used += 1
        
        return validated_actions
    
    def _estimate_esi_from_features(self, vitals: np.ndarray, acuity_hint: float) -> int:
        """Estimate ESI level from vitals and acuity hint."""
        hr, bp_sys, bp_dia, spo2, rr, temp, gcs = vitals
        
        esi_score = 3  # Default
        
        # Check critical indicators
        critical_count = 0
        
        if hr != -1 and (hr > 140 or hr < 50):
            critical_count += 1
        if bp_sys != -1 and bp_sys < 80:
            critical_count += 1
        if spo2 != -1 and spo2 < 85:
            critical_count += 1
        if gcs != -1 and gcs < 8:
            critical_count += 1
        
        if critical_count >= 2:
            esi_score = 1
        elif critical_count >= 1:
            esi_score = 2
        elif acuity_hint > 0.7:
            esi_score = 2
        elif acuity_hint > 0.4:
            esi_score = 3
        elif acuity_hint > 0.2:
            esi_score = 4
        else:
            esi_score = 5
        
        return esi_score
    
    def reset_episode(self):
        """Reset episode statistics."""
        self.stats["episodes"] += 1
        self.stats["reasoning_traces"] = []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        return self.stats.copy()
    
    def predict(self, observation: Dict[str, Any], deterministic: bool = True) -> np.ndarray:
        """
        Predict action for given observation (compatible with stable-baselines3 interface).
        
        Args:
            observation: Environment observation
            deterministic: If True, use deterministic policy (always true for LLM agent)
            
        Returns:
            Selected actions
        """
        return self.select_action(observation)
    
    def get_reasoning_trace(self) -> List[str]:
        """Get the reasoning traces from LLM calls."""
        return self.stats["reasoning_traces"].copy()
    
    def save_reasoning_log(self, filename: str):
        """Save reasoning traces to file."""
        with open(filename, 'w') as f:
            for i, trace in enumerate(self.stats["reasoning_traces"]):
                f.write(f"=== LLM Call {i+1} ===\n")
                f.write(trace)
                f.write("\n\n")
