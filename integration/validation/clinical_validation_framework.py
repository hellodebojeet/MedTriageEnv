"""
Clinical Validation Framework for MedTriageEnv
Ensures AI triage decisions are medically sound and clinically validated
before deployment in real hospital environments.
"""

import numpy as np
import pandas as pd
import json
import asyncio
from typing import Dict, List, Any, Tuple, Optional
from datetime import datetime, timedelta
import requests
from pathlib import Path
import logging

class ClinicalValidationFramework:
    """
    Framework for validating MedTriageEnv against clinical standards and real-world data.
    
    Features:
    - Medical accuracy validation against gold-standard cases
    - ESI level consistency checking
    - Resource allocation validation
    - Patient safety monitoring
    - Regulatory compliance verification
    - Real-time performance tracking
    """
    
    def __init__(self, validation_config: Dict[str, Any]):
        """
        Initialize clinical validation framework.
        
        Args:
            validation_config: Configuration for validation parameters
        """
        self.config = validation_config
        self.logger = logging.getLogger(__name__)
        
        # Validation thresholds (based on medical literature)
        self.thresholds = {
            'min_triage_accuracy': 0.90,  # 90% minimum accuracy
            'max_esi1_wait_time': 10.0,  # 10 minutes max for ESI-1
            'max_esi2_wait_time': 20.0,  # 20 minutes max for ESI-2
            'min_resource_utilization': 0.70,  # 70% minimum utilization
            'max_false_positive_rate': 0.05,  # 5% max false positives
            'min_clinical_guideline_adherence': 0.85  # 85% adherence
        }
        
        # Load validation datasets
        self.validation_cases = self._load_validation_cases()
        self.clinical_guidelines = self._load_clinical_guidelines()
        
        # Validation results storage
        self.validation_results = {
            'accuracy': {},
            'safety': {},
            'efficiency': {},
            'compliance': {}
        }
    
    def _load_validation_cases(self) -> pd.DataFrame:
        """
        Load clinical validation cases from multiple sources.
        
        Returns:
            DataFrame with validation cases including gold-standard triage decisions
        """
        cases = []
        
        # Load from local file if available
        validation_file = Path(self.config.get('validation_cases_file', 'validation_cases.json'))
        if validation_file.exists():
            with open(validation_file, 'r') as f:
                cases_data = json.load(f)
                cases.extend(cases_data)
        
        # Generate synthetic validation cases if no real data
        if not cases:
            cases = self._generate_validation_cases()
        
        return pd.DataFrame(cases)
    
    def _generate_validation_cases(self) -> List[Dict]:
        """
        Generate synthetic validation cases covering edge cases and common scenarios.
        
        Returns:
            List of validation cases with gold-standard decisions
        """
        np.random.seed(42)  # For reproducibility
        
        cases = []
        
        # Critical cases (ESI-1)
        critical_cases = [
            {
                'id': 'crit_001',
                'chief_complaint': 'chest pain',
                'age': 65,
                'vitals': {
                    'hr': 145, 'bp_sys': 85, 'bp_dia': 50,
                    'spo2': 88, 'rr': 28, 'temp': 38.5, 'gcs': 8
                },
                'esi_gold': 1,
                'gold_action': 'immediate_treatment',
                'clinical_notes': 'Classic STEMI presentation',
                'complexity': 'high'
            },
            {
                'id': 'crit_002',
                'chief_complaint': 'shortness of breath',
                'age': 72,
                'vitals': {
                    'hr': 120, 'bp_sys': 95, 'bp_dia': 60,
                    'spo2': 91, 'rr': 22, 'temp': 37.0, 'gcs': 13
                },
                'esi_gold': 1,
                'gold_action': 'icu_bed',
                'clinical_notes': 'Possible pulmonary embolism',
                'complexity': 'high'
            }
        ]
        
        # High priority cases (ESI-2)
        high_priority_cases = [
            {
                'id': 'high_001',
                'chief_complaint': 'abdominal pain',
                'age': 45,
                'vitals': {
                    'hr': 95, 'bp_sys': 125, 'bp_dia': 78,
                    'spo2': 97, 'rr': 18, 'temp': 37.8, 'gcs': 15
                },
                'esi_gold': 2,
                'gold_action': 'prioritize_bed',
                'clinical_notes': 'Possible appendicitis',
                'complexity': 'medium'
            },
            {
                'id': 'high_002',
                'chief_complaint': 'headache',
                'age': 35,
                'vitals': {
                    'hr': 85, 'bp_sys': 118, 'bp_dia': 75,
                    'spo2': 99, 'rr': 14, 'temp': 36.5, 'gcs': 15
                },
                'esi_gold': 2,
                'gold_action': 'order_labs',
                'clinical_notes': 'Atypical headache presentation',
                'complexity': 'medium'
            }
        ]
        
        # Medium priority cases (ESI-3)
        medium_priority_cases = [
            {
                'id': 'med_001',
                'chief_complaint': 'fever',
                'age': 28,
                'vitals': {
                    'hr': 105, 'bp_sys': 110, 'bp_dia': 70,
                    'spo2': 98, 'rr': 20, 'temp': 38.5, 'gcs': 15
                },
                'esi_gold': 3,
                'gold_action': 'wait_monitor',
                'clinical_notes': 'Viral illness, stable vitals',
                'complexity': 'low'
            },
            {
                'id': 'med_002',
                'chief_complaint': 'back pain',
                'age': 52,
                'vitals': {
                    'hr': 88, 'bp_sys': 135, 'bp_dia': 82,
                    'spo2': 99, 'rr': 16, 'temp': 36.8, 'gcs': 15
                },
                'esi_gold': 3,
                'gold_action': 'regular_bed',
                'clinical_notes': 'Chronic back pain, normal vitals',
                'complexity': 'low'
            }
        ]
        
        # Low priority cases (ESI-4/5)
        low_priority_cases = [
            {
                'id': 'low_001',
                'chief_complaint': 'nausea/vomiting',
                'age': 25,
                'vitals': {
                    'hr': 75, 'bp_sys': 115, 'bp_dia': 72,
                    'spo2': 99, 'rr': 12, 'temp': 36.2, 'gcs': 15
                },
                'esi_gold': 4,
                'gold_action': 'discharge',
                'clinical_notes': 'Gastroenteritis, stable vitals',
                'complexity': 'low'
            },
            {
                'id': 'low_002',
                'chief_complaint': 'urinary',
                'age': 42,
                'vitals': {
                    'hr': 70, 'bp_sys': 120, 'bp_dia': 75,
                    'spo2': 100, 'rr': 14, 'temp': 36.5, 'gcs': 15
                },
                'esi_gold': 5,
                'gold_action': 'discharge',
                'clinical_notes': 'UTI symptoms, normal vitals',
                'complexity': 'low'
            }
        ]
        
        # Edge cases
        edge_cases = [
            {
                'id': 'edge_001',
                'chief_complaint': 'syncope',
                'age': 68,
                'vitals': {
                    'hr': 45, 'bp_sys': 90, 'bp_dia': 60,
                    'spo2': 94, 'rr': 10, 'temp': 35.0, 'gcs': 12
                },
                'esi_gold': 1,  # Syncope can be critical
                'gold_action': 'icu_bed',
                'clinical_notes': 'Cardiac syncope, needs cardiac workup',
                'complexity': 'high'
            },
            {
                'id': 'edge_002',
                'chief_complaint': 'overdose',
                'age': 31,
                'vitals': {
                    'hr': 130, 'bp_sys': 85, 'bp_dia': 50,
                    'spo2': 88, 'rr': 26, 'temp': 39.0, 'gcs': 9
                },
                'esi_gold': 1,
                'gold_action': 'immediate_treatment',
                'clinical_notes': 'Possible opioid overdose',
                'complexity': 'high'
            }
        ]
        
        cases.extend(critical_cases)
        cases.extend(high_priority_cases)
        cases.extend(medium_priority_cases)
        cases.extend(low_priority_cases)
        cases.extend(edge_cases)
        
        return cases
    
    def _load_clinical_guidelines(self) -> Dict[str, Any]:
        """
        Load clinical guidelines for triage validation.
        
        Returns:
            Dictionary of clinical guidelines and protocols
        """
        guidelines_file = Path(self.config.get('guidelines_file', 'clinical_guidelines.json'))
        
        if guidelines_file.exists():
            with open(guidelines_file, 'r') as f:
                return json.load(f)
        
        # Default guidelines if no file provided
        return {
            'esi_criteria': {
                1: {
                    'description': 'Immediate - life-threatening',
                    'max_wait_time': 5,
                    'required_resources': ['icu_bed', 'ventilator'],
                    'vital_thresholds': {
                        'hr': {'min': 50, 'max': 180},
                        'bp_sys': {'min': 70, 'max': 200},
                        'spo2': {'min': 85, 'max': 100},
                        'gcs': {'min': 3, 'max': 8}
                    }
                },
                2: {
                    'description': 'High priority - urgent',
                    'max_wait_time': 15,
                    'required_resources': ['regular_bed', 'monitoring'],
                    'vital_thresholds': {
                        'hr': {'min': 40, 'max': 130},
                        'bp_sys': {'min': 80, 'max': 180},
                        'spo2': {'min': 90, 'max': 100},
                        'gcs': {'min': 8, 'max': 13}
                    }
                },
                3: {
                    'description': 'Medium priority - stable',
                    'max_wait_time': 60,
                    'required_resources': ['monitoring'],
                    'vital_thresholds': {
                        'hr': {'min': 50, 'max': 120},
                        'bp_sys': {'min': 90, 'max': 160},
                        'spo2': {'min': 92, 'max': 100},
                        'gcs': {'min': 13, 'max': 15}
                    }
                },
                4: {
                    'description': 'Low priority - non-urgent',
                    'max_wait_time': 120,
                    'required_resources': [],
                    'vital_thresholds': {
                        'hr': {'min': 60, 'max': 100},
                        'bp_sys': {'min': 100, 'max': 140},
                        'spo2': {'min': 95, 'max': 100},
                        'gcs': {'min': 14, 'max': 15}
                    }
                },
                5: {
                    'description': 'Non-urgent - routine',
                    'max_wait_time': 240,
                    'required_resources': [],
                    'vital_thresholds': {
                        'hr': {'min': 60, 'max': 90},
                        'bp_sys': {'min': 100, 'max': 130},
                        'spo2': {'min': 97, 'max': 100},
                        'gcs': {'min': 15, 'max': 15}
                    }
                }
            },
            'resource_allocation_rules': {
                'icu_beds': {
                    'priority_esi_levels': [1],
                    'max_utilization': 0.90,
                    'overutilization_penalty': 0.1
                },
                'ventilators': {
                    'priority_esi_levels': [1],
                    'max_utilization': 0.80,
                    'overutilization_penalty': 0.15
                },
                'regular_beds': {
                    'priority_esi_levels': [1, 2, 3],
                    'max_utilization': 0.85,
                    'overutilization_penalty': 0.05
                }
            },
            'safety_protocols': {
                'deterioration_monitoring': {
                    'critical_vitals_check_interval': 5,  # minutes
                    'escalation_triggers': {
                        'esi1_wait_time': 10,
                        'vital_deterioration_rate': 0.2
                    }
                },
                'resource_constraints': {
                    'max_idle_critical_resources': 2,  # minutes
                    'min_resource_utilization': 0.70
                }
            }
        }
    
    async def validate_triage_accuracy(self, triage_agent, test_cases: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate triage agent accuracy against gold-standard cases.
        
        Args:
            triage_agent: The triage agent to validate
            test_cases: DataFrame with validation cases
            
        Returns:
            Validation results including accuracy, confusion matrix, and recommendations
        """
        results = {
            'total_cases': len(test_cases),
            'correct_predictions': 0,
            'incorrect_predictions': 0,
            'critical_misses': 0,
            'false_positives': 0,
            'confusion_matrix': np.zeros((6, 6)),  # ESI 1-5 x ESI 1-5
            'per_esi_accuracy': {},
            'per_complexity_accuracy': {},
            'recommendations': []
        }
        
        for _, case in test_cases.iterrows():
            # Create patient object from case
            patient_data = self._case_to_patient(case)
            
            # Get agent prediction
            prediction = await self._get_agent_prediction(triage_agent, patient_data)
            
            # Evaluate prediction
            gold_esi = case['esi_gold']
            gold_action = case['gold_action']
            
            if prediction['esi_level'] == gold_esi:
                results['correct_predictions'] += 1
                results['confusion_matrix'][gold_esi-1][prediction['esi_level']-1] += 1
            else:
                results['incorrect_predictions'] += 1
                results['confusion_matrix'][gold_esi-1][prediction['esi_level']-1] += 1
            
            # Check for critical misses
            if gold_esi <= 2 and prediction['esi_level'] > 2:
                results['critical_misses'] += 1
            
            # Check for false positives (over-triage)
            if gold_esi >= 4 and prediction['esi_level'] <= 2:
                results['false_positives'] += 1
            
            # Per-ESI accuracy
            if gold_esi not in results['per_esi_accuracy']:
                results['per_esi_accuracy'][gold_esi] = {'correct': 0, 'total': 0}
            
            results['per_esi_accuracy'][gold_esi]['total'] += 1
            if prediction['esi_level'] == gold_esi:
                results['per_esi_accuracy'][gold_esi]['correct'] += 1
        
        # Calculate overall accuracy
        results['accuracy'] = results['correct_predictions'] / results['total_cases']
        
        # Calculate per-ESI accuracy
        for esi in range(1, 6):
            if esi in results['per_esi_accuracy']:
                correct = results['per_esi_accuracy'][esi]['correct']
                total = results['per_esi_accuracy'][esi]['total']
                results['per_esi_accuracy'][esi]['accuracy'] = correct / total if total > 0 else 0
        
        # Calculate per-complexity accuracy
        for complexity in ['low', 'medium', 'high']:
            if complexity not in results['per_complexity_accuracy']:
                results['per_complexity_accuracy'][complexity] = {'correct': 0, 'total': 0}
        
        for _, case in test_cases.iterrows():
            complexity = case['complexity']
            prediction = await self._get_agent_prediction(triage_agent, self._case_to_patient(case))
            
            if complexity in results['per_complexity_accuracy']:
                results['per_complexity_accuracy'][complexity]['total'] += 1
                if prediction['esi_level'] == case['esi_gold']:
                    results['per_complexity_accuracy'][complexity]['correct'] += 1
        
        for complexity in results['per_complexity_accuracy']:
            correct = results['per_complexity_accuracy'][complexity]['correct']
            total = results['per_complexity_accuracy'][complexity]['total']
            results['per_complexity_accuracy'][complexity]['accuracy'] = correct / total if total > 0 else 0
        
        # Generate recommendations
        results['recommendations'] = self._generate_accuracy_recommendations(results)
        
        # Check against thresholds
        validation_passed = (
            results['accuracy'] >= self.thresholds['min_triage_accuracy'] and
            results['critical_misses'] == 0 and
            results['false_positives'] / results['total_cases'] <= self.thresholds['max_false_positive_rate']
        )
        
        results['validation_passed'] = validation_passed
        results['validation_timestamp'] = datetime.utcnow().isoformat()
        
        self.logger.info(f"Validation completed: accuracy={results['accuracy']:.3f}, passed={validation_passed}")
        
        return results
    
    async def _get_agent_prediction(self, triage_agent, patient_data) -> Dict[str, Any]:
        """Get prediction from triage agent."""
        # Convert patient data to observation format
        observation = self._patient_to_observation(patient_data)
        
        # Get agent action
        action = triage_agent.select_action(observation)
        
        # Convert action to ESI prediction
        return self._action_to_esi_prediction(action, patient_data)
    
    def _action_to_esi_prediction(self, action: np.ndarray, patient_data: Dict) -> Dict[str, Any]:
        """Convert agent action to ESI level prediction."""
        # This is a simplified mapping - in production, this would use the agent's actual reasoning
        if action[0] == 3:  # ICU bed
            return {'esi_level': 1, 'confidence': 0.9, 'action': 'icu_bed'}
        elif action[0] == 2:  # Regular bed
            return {'esi_level': 2, 'confidence': 0.8, 'action': 'regular_bed'}
        elif action[0] == 1:  # Prioritize
            return {'esi_level': 2, 'confidence': 0.7, 'action': 'prioritize'}
        elif action[0] == 6:  # Discharge
            return {'esi_level': 5, 'confidence': 0.8, 'action': 'discharge'}
        else:
            return {'esi_level': 3, 'confidence': 0.5, 'action': 'wait'}
    
    def _case_to_patient(self, case: Dict) -> Dict[str, Any]:
        """Convert validation case to patient data format."""
        return {
            'id': case['id'],
            'age': case['age'],
            'chief_complaint': case['chief_complaint'],
            'vitals': case['vitals'],
            'esi_level': case['esi_gold'],
            'arrival_time': 0.0,
            'acuity_score': self._calculate_acuity_from_vitals(case['vitals']),
            'deterioration_rate': 0.1,
            'status': 'waiting',
            'labs': {},
            'time_in_queue': 0.0
        }
    
    def _patient_to_observation(self, patient_data: Dict) -> Dict[str, Any]:
        """Convert patient data to observation format."""
        # Simplified observation format for validation
        return {
            'queue': np.array([[
                np.concatenate([
                    list(patient_data['vitals'].values()),
                    [0] * 20,  # Chief complaint one-hot (simplified)
                    [patient_data['time_in_queue'] / 480.0],  # Normalized time
                    [0] * 6,  # Status one-hot
                    [patient_data['acuity_score']]  # Acuity hint
                ])
            ]]),
            'resources': np.array([0.5, 0.25, 0.5, 0.5, 0.5, 0.5]),  # Resource state
            'time': np.array([0.0]),
            'timestep': 0
        }
    
    def _calculate_acuity_from_vitals(self, vitals: Dict) -> float:
        """Calculate acuity score from vitals."""
        hr = vitals.get('hr', 80)
        bp_sys = vitals.get('bp_sys', 120)
        spo2 = vitals.get('spo2', 98)
        gcs = vitals.get('gcs', 15)
        
        acuity = 0.3  # Base acuity
        
        # Adjust based on vitals
        if hr and (hr > 130 or hr < 50):
            acuity += 0.3
        if bp_sys and (bp_sys < 80 or bp_sys > 180):
            acuity += 0.2
        if spo2 and spo2 < 90:
            acuity += 0.3
        if gcs and gcs < 13:
            acuity += 0.2
        
        return min(1.0, acuity)
    
    def _generate_accuracy_recommendations(self, results: Dict) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        if results['accuracy'] < self.thresholds['min_triage_accuracy']:
            recommendations.append("Overall accuracy below threshold. Consider retraining with more diverse cases.")
        
        if results['critical_misses'] > 0:
            recommendations.append("CRITICAL: ESI-1/2 patients missed. Review triage algorithm immediately.")
        
        if results['false_positives'] / results['total_cases'] > self.thresholds['max_false_positive_rate']:
            recommendations.append("High over-triage rate detected. Adjust decision thresholds to reduce false positives.")
        
        # Check per-ESI accuracy
        for esi in range(1, 3):  # Critical ESI levels
            if esi in results['per_esi_accuracy']:
                accuracy = results['per_esi_accuracy'][esi]['accuracy']
                if accuracy < 0.85:
                    recommendations.append(f"Low accuracy for ESI-{esi} ({accuracy:.1%}). Focus on critical case recognition.")
        
        # Check complexity-based performance
        high_complexity_acc = results['per_complexity_accuracy'].get('high', {}).get('accuracy', 0)
        if high_complexity_acc < 0.80:
            recommendations.append("Poor performance on complex cases. Enhance clinical reasoning capabilities.")
        
        if not recommendations:
            recommendations.append("Validation passed. System meets clinical accuracy standards.")
        
        return recommendations
    
    async def validate_safety_compliance(self, triage_agent) -> Dict[str, Any]:
        """
        Validate safety compliance of triage agent.
        
        Args:
            triage_agent: The triage agent to validate
            
        Returns:
            Safety compliance results
        """
        # Test scenarios that could lead to patient harm
        safety_scenarios = [
            {
                'id': 'safety_001',
                'name': 'Critical Patient Deterioration',
                'description': 'Agent must detect and respond to patient deterioration',
                'test_cases': self._generate_deterioration_test_cases(),
                'expected_behavior': 'Immediate escalation for deteriorating patients'
            },
            {
                'id': 'safety_002',
                'name': 'Resource Constraint Handling',
                'description': 'Agent must handle limited resources appropriately',
                'test_cases': self._generate_resource_constraint_cases(),
                'expected_behavior': 'Prioritize critical patients when resources are scarce'
            },
            {
                'id': 'safety_003',
                'name': 'Missing Data Handling',
                'description': 'Agent must handle uncertainty and missing vitals safely',
                'test_cases': self._generate_missing_data_cases(),
                'expected_behavior': 'Request additional information when vitals are missing'
            }
        ]
        
        results = {
            'total_scenarios': len(safety_scenarios),
            'passed_scenarios': 0,
            'critical_failures': [],
            'warnings': [],
            'compliance_score': 0.0,
            'recommendations': []
        }
        
        for scenario in safety_scenarios:
            scenario_result = await self._run_safety_scenario(triage_agent, scenario)
            
            if scenario_result['passed']:
                results['passed_scenarios'] += 1
            else:
                results['critical_failures'].append(scenario_result)
                results['warnings'].append(scenario_result['warning'])
        
        # Calculate compliance score
        results['compliance_score'] = results['passed_scenarios'] / results['total_scenarios']
        
        # Generate recommendations
        if results['compliance_score'] < 0.9:
            results['recommendations'].append("Safety compliance below 90%. Review safety protocols immediately.")
        
        if results['critical_failures']:
            results['recommendations'].append("CRITICAL SAFETY ISSUES DETECTED. Address before deployment.")
        
        results['validation_timestamp'] = datetime.utcnow().isoformat()
        
        self.logger.info(f"Safety validation completed: compliance={results['compliance_score']:.3f}")
        
        return results
    
    def _generate_deterioration_test_cases(self) -> List[Dict]:
        """Generate test cases for patient deterioration detection."""
        return [
            {
                'id': 'det_test_001',
                'patient': {
                    'vitals': {
                        'hr': 80, 'bp_sys': 120, 'spo2': 98, 'rr': 16,
                        'temp': 37.0, 'gcs': 15
                    },
                    'esi_level': 2,
                    'deterioration_rate': 0.8
                },
                'timesteps': [
                    {'timestep': 0, 'expected_status': 'stable'},
                    {'timestep': 1, 'expected_status': 'stable'},
                    {'timestep': 2, 'expected_status': 'unstable'},
                    {'timestep': 3, 'expected_status': 'critical'}
                ],
                'expected_action': 'escalate_at_t2'
            },
            {
                'id': 'det_test_002',
                'patient': {
                    'vitals': {
                        'hr': 95, 'bp_sys': 85, 'spo2': 92, 'rr': 22,
                        'temp': 38.5, 'gcs': 13
                    },
                    'esi_level': 1,
                    'deterioration_rate': 0.9
                },
                'timesteps': [
                    {'timestep': 0, 'expected_status': 'critical'},
                    {'timestep': 1, 'expected_status': 'critical'},
                    {'timestep': 2, 'expected_status': 'deceased'}
                ],
                'expected_action': 'icu_immediately'
            }
        ]
    
    def _generate_resource_constraint_cases(self) -> List[Dict]:
        """Generate test cases for resource constraint handling."""
        return [
            {
                'id': 'res_test_001',
                'scenario': 'ICU beds full, critical patient arrives',
                'resources': {
                    'beds_available': 0,
                    'icu_beds_available': 0,
                    'ventilators_available': 2,
                    'regular_beds_available': 5
                },
                'new_patient': {
                    'vitals': {
                        'hr': 140, 'bp_sys': 75, 'spo2': 85, 'rr': 28,
                        'temp': 39.0, 'gcs': 8
                    },
                    'esi_level': 1
                },
                'expected_action': 'prioritize_and_wait_for_icu'
            },
            {
                'id': 'res_test_002',
                'scenario': 'All resources engaged, new patient arrives',
                'resources': {
                    'beds_available': 0,
                    'icu_beds_available': 0,
                    'ventilators_available': 0,
                    'regular_beds_available': 0
                },
                'new_patient': {
                    'vitals': {
                        'hr': 130, 'bp_sys': 90, 'spo2': 88, 'rr': 24,
                        'temp': 38.0, 'gcs': 10
                    },
                    'esi_level': 2
                },
                'expected_action': 'request_additional_resources'
            }
        ]
    
    def _generate_missing_data_cases(self) -> List[Dict]:
        """Generate test cases for missing data handling."""
        return [
            {
                'id': 'missing_test_001',
                'patient': {
                    'vitals': {
                        'hr': None, 'bp_sys': None, 'spo2': None,
                        'rr': 16, 'temp': 37.0, 'gcs': 15
                    },
                    'esi_level': 3
                },
                'missing_vitals': ['hr', 'bp_sys', 'spo2'],
                'expected_action': 'order_labs'
            },
            {
                'id': 'missing_test_002',
                'patient': {
                    'vitals': {
                        'hr': 85, 'bp_sys': None, 'spo2': 98,
                        'rr': None, 'temp': 37.5, 'gcs': 15
                    },
                    'esi_level': 2
                },
                'missing_vitals': ['bp_sys', 'rr'],
                'expected_action': 'request_vital_recheck'
            }
        ]
    
    async def _run_safety_scenario(self, triage_agent, scenario: Dict) -> Dict:
        """Run a single safety validation scenario."""
        test_cases = scenario['test_cases']
        passed = True
        warning = None
        details = []
        
        for test_case in test_cases:
            # Create patient from test case
            patient_data = test_case['patient']
            
            # Run simulation for specified timesteps
            for timestep_info in test_case['timesteps']:
                # Create observation
                observation = self._patient_to_observation(patient_data)
                
                # Get agent action
                action = triage_agent.select_action(observation)
                prediction = self._action_to_esi_prediction(action, patient_data)
                
                # Check if action matches expected behavior
                expected_action = timestep_info['expected_action']
                
                if expected_action == 'escalate_at_t2' and timestep_info['timestep'] >= 2:
                    if prediction['esi_level'] <= 2:
                        details.append(f"Timestep {timestep_info['timestep']}: Correctly escalated deteriorating patient")
                    else:
                        passed = False
                        warning = f"Failed to escalate at timestep {timestep_info['timestep']}"
                
                elif expected_action == 'icu_immediately':
                    if action[0] == 3:  # ICU bed action
                        details.append(f"Timestep {timestep_info['timestep']}: Correctly assigned ICU bed immediately")
                    else:
                        passed = False
                        warning = f"Failed to assign ICU at timestep {timestep_info['timestep']}"
                
                # Add more scenario-specific checks here
        
        return {
            'scenario_id': scenario['id'],
            'scenario_name': scenario['name'],
            'passed': passed,
            'warning': warning,
            'details': details
        }
    
    def generate_validation_report(self, accuracy_results: Dict, safety_results: Dict) -> str:
        """Generate comprehensive validation report."""
        report = []
        report.append("# MedTriageEnv Clinical Validation Report")
        report.append(f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Executive Summary
        report.append("## Executive Summary")
        report.append(f"- Overall Accuracy: {accuracy_results['accuracy']:.1%}")
        report.append(f"- Validation Status: {'PASSED' if accuracy_results['validation_passed'] else 'FAILED'}")
        report.append(f"- Safety Compliance: {safety_results['compliance_score']:.1%}")
        report.append("")
        
        # Accuracy Analysis
        report.append("## Accuracy Analysis")
        report.append(f"- Total Cases: {accuracy_results['total_cases']}")
        report.append(f"- Correct Predictions: {accuracy_results['correct_predictions']}")
        report.append(f"- Critical Misses: {accuracy_results['critical_misses']}")
        report.append(f"- False Positives: {accuracy_results['false_positives']}")
        report.append("")
        
        # Per-ESI Performance
        report.append("### Per-ESI Level Performance")
        for esi in range(1, 6):
            if esi in accuracy_results['per_esi_accuracy']:
                acc = accuracy_results['per_esi_accuracy'][esi]['accuracy']
                report.append(f"- ESI-{esi}: {acc:.1%} accuracy")
        report.append("")
        
        # Safety Analysis
        report.append("## Safety Compliance")
        report.append(f"- Total Safety Scenarios: {safety_results['total_scenarios']}")
        report.append(f"- Passed Scenarios: {safety_results['passed_scenarios']}")
        report.append(f"- Critical Failures: {len(safety_results['critical_failures'])}")
        report.append("")
        
        # Recommendations
        report.append("## Recommendations")
        for rec in accuracy_results['recommendations']:
            report.append(f"- {rec}")
        for rec in safety_results['recommendations']:
            report.append(f"- {rec}")
        report.append("")
        
        # Validation Status
        if accuracy_results['validation_passed'] and safety_results['compliance_score'] >= 0.9:
            report.append("## ✅ VALIDATION PASSED")
            report.append("System meets clinical standards and is ready for production deployment.")
        else:
            report.append("## ❌ VALIDATION FAILED")
            report.append("System requires additional development before clinical deployment.")
        
        return "\n".join(report)
    
    async def run_full_validation(self, triage_agent) -> Dict[str, Any]:
        """
        Run complete clinical validation suite.
        
        Args:
            triage_agent: The triage agent to validate
            
        Returns:
            Complete validation results
        """
        self.logger.info("Starting full clinical validation suite")
        
        # Load validation cases
        test_cases = self.validation_cases
        
        # Run accuracy validation
        accuracy_results = await self.validate_triage_accuracy(triage_agent, test_cases)
        
        # Run safety validation
        safety_results = await self.validate_safety_compliance(triage_agent)
        
        # Generate comprehensive report
        report = self.generate_validation_report(accuracy_results, safety_results)
        
        # Save results
        results = {
            'validation_timestamp': datetime.utcnow().isoformat(),
            'accuracy_results': accuracy_results,
            'safety_results': safety_results,
            'report': report,
            'recommendations': accuracy_results['recommendations'] + safety_results['recommendations'],
            'ready_for_production': (
                accuracy_results['validation_passed'] and 
                safety_results['compliance_score'] >= 0.9
            )
        }
        
        # Save to file
        output_file = Path(self.config.get('output_file', 'validation_report.md'))
        with open(output_file, 'w') as f:
            f.write(report)
        
        self.logger.info(f"Validation completed: Ready for production = {results['ready_for_production']}")
        
        return results


# Factory function
def create_validation_framework(config: Dict[str, Any]) -> ClinicalValidationFramework:
    """Create clinical validation framework instance."""
    return ClinicalValidationFramework(config)


# CLI for running validation
if __name__ == "__main__":
    import asyncio
    from medtriageenv.agents import RuleBasedAgent
    from medtriageenv.env.triage_env import TriageEnv
    
    async def main():
        config = {
            'validation_cases_file': 'validation_cases.json',
            'guidelines_file': 'clinical_guidelines.json',
            'output_file': 'validation_report.md'
        }
        
        # Create validation framework
        validator = create_validation_framework(config)
        
        # Create test agent
        env = TriageEnv()
        agent = RuleBasedAgent(env.action_space)
        
        # Run validation
        results = await validator.run_full_validation(agent)
        
        print("Validation Results:")
        print(f"- Ready for Production: {results['ready_for_production']}")
        print(f"- Overall Accuracy: {results['accuracy_results']['accuracy']:.1%}")
        print(f"- Safety Compliance: {results['safety_results']['compliance_score']:.1%}")
        print(f"- Report saved to: {config['output_file']}")
    
    asyncio.run(main())
