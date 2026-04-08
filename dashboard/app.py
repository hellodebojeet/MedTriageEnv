import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import json
from typing import Dict, List, Any, Optional

from env.triage_env import TriageEnv, TriageConfig
from agents.random_agent import RandomAgent
from agents.rule_based_agent import RuleBasedAgent
from agents.llm_agent import LLMAgent


class TriageDashboard:
    """Streamlit dashboard for visualizing MedTriage environment."""
    
    def __init__(self):
        """Initialize dashboard."""
        self.env = None
        self.agent = None
        self.episode_history = []
        self.current_observation = None
        self.reward_history = []
        self.action_history = []
        
    def run(self):
        """Run the Streamlit dashboard."""
        st.set_page_config(
            page_title="MedTriage Environment Dashboard",
            page_icon="🏥",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("🏥 MedTriage Environment Dashboard")
        st.markdown("Real-time visualization of AI-driven emergency room triage")
        
        # Sidebar controls
        self._setup_sidebar()
        
        # Main content
        if st.session_state.get("env_initialized", False):
            self._render_main_content()
        else:
            st.info("👈 Configure the environment in the sidebar and click 'Initialize Environment'")
    
    def _setup_sidebar(self):
        """Setup sidebar controls."""
        st.sidebar.header("Configuration")
        
        # Environment configuration
        st.sidebar.subheader("Environment Settings")
        
        col1, col2 = st.sidebar.columns(2)
        with col1:
            n_beds = st.number_input("Beds", min_value=1, max_value=20, value=8)
            n_icu_beds = st.number_input("ICU Beds", min_value=0, max_value=10, value=2)
        with col2:
            n_ventilators = st.number_input("Ventilators", min_value=0, max_value=10, value=2)
            max_patients = st.number_input("Max Queue", min_value=5, max_value=20, value=12)
        
        sim_duration = st.sidebar.slider("Simulation Duration (min)", 60, 720, 480)
        missingness_rate = st.sidebar.slider("Missing Data Rate", 0.0, 0.5, 0.25)
        
        # Scenario selection
        st.sidebar.subheader("Scenario")
        scenario_seed = st.sidebar.selectbox(
            "Scenario Seed",
            options=list(range(10)),
            format_func=lambda x: f"Seed {x}: {self._get_scenario_name(x)}"
        )
        
        # Agent selection
        st.sidebar.subheader("Agent Selection")
        agent_type = st.sidebar.selectbox(
            "Agent Type",
            ["random", "rule_based", "llm"],
            format_func=lambda x: {
                "random": "Random Agent",
                "rule_based": "Rule-Based Agent", 
                "llm": "LLM Agent (GPT-4)"
            }[x]
        )
        
        # LLM configuration (if selected)
        if agent_type == "llm":
            api_key = st.sidebar.text_input("OpenAI API Key", type="password")
            model_name = st.sidebar.selectbox("Model", ["gpt-4o", "gpt-4", "gpt-3.5-turbo"])
        else:
            api_key = None
            model_name = "gpt-4o"
        
        # Initialize button
        if st.sidebar.button("Initialize Environment", type="primary"):
            self._initialize_environment(
                TriageConfig(
                    n_beds=n_beds,
                    n_icu_beds=n_icu_beds,
                    n_ventilators=n_ventilators,
                    max_patients_in_queue=max_patients,
                    sim_duration_minutes=sim_duration,
                    missingness_rate=missingness_rate,
                    seed=scenario_seed
                ),
                agent_type,
                api_key,
                model_name
            )
        
        # Control buttons
        st.sidebar.subheader("Controls")
        
        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button("Step", disabled=not st.session_state.get("env_initialized", False)):
                self._step_environment()
        with col2:
            if st.button("Run Episode", disabled=not st.session_state.get("env_initialized", False)):
                self._run_full_episode()
        
        if st.sidebar.button("Reset", disabled=not st.session_state.get("env_initialized", False)):
            self._reset_environment()
    
    def _initialize_environment(self, config: TriageConfig, agent_type: str, api_key: str, model_name: str):
        """Initialize environment and agent."""
        try:
            # Create environment
            self.env = TriageEnv(config)
            
            # Create agent
            if agent_type == "random":
                self.agent = RandomAgent(self.env.action_space)
            elif agent_type == "rule_based":
                self.agent = RuleBasedAgent(self.env.action_space)
            elif agent_type == "llm":
                if not api_key:
                    st.error("OpenAI API key required for LLM agent")
                    return
                self.agent = LLMAgent(self.env.action_space, model_name=model_name, api_key=api_key)
            
            # Reset environment
            obs, info = self.env.reset()
            self.current_observation = obs
            
            # Clear history
            self.episode_history = []
            self.reward_history = []
            self.action_history = []
            
            # Update session state
            st.session_state.env_initialized = True
            st.session_state.config = config
            st.session_state.agent_type = agent_type
            
            st.success("Environment initialized successfully!")
            
        except Exception as e:
            st.error(f"Failed to initialize environment: {str(e)}")
    
    def _step_environment(self):
        """Execute one timestep."""
        if not self.env or not self.agent:
            return
        
        try:
            # Get agent action
            action = self.agent.select_action(self.current_observation)
            
            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Update state
            self.current_observation = obs
            self.reward_history.append(reward)
            self.action_history.append(action.tolist())
            
            # Add to episode history
            self.episode_history.append({
                "timestep": self.env.current_timestep,
                "sim_time": self.env.sim_time,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "n_patients": len([p for p in self.env.patients if p is not None]),
                "resources": self.env.resources.copy()
            })
            
            if terminated or truncated:
                st.success("Episode completed!")
            
            # Rerun to update display
            st.rerun()
            
        except Exception as e:
            st.error(f"Error during step: {str(e)}")
    
    def _run_full_episode(self):
        """Run complete episode automatically."""
        if not self.env or not self.agent:
            return
        
        try:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            max_timesteps = self.env.total_timesteps
            
            while True:
                # Get agent action
                action = self.agent.select_action(self.current_observation)
                
                # Step environment
                obs, reward, terminated, truncated, info = self.env.step(action)
                
                # Update state
                self.current_observation = obs
                self.reward_history.append(reward)
                self.action_history.append(action.tolist())
                
                # Add to episode history
                self.episode_history.append({
                    "timestep": self.env.current_timestep,
                    "sim_time": self.env.sim_time,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "n_patients": len([p for p in self.env.patients if p is not None]),
                    "resources": self.env.resources.copy()
                })
                
                # Update progress
                progress = self.env.current_timesteps / max_timesteps
                progress_bar.progress(progress)
                status_text.text(f"Timestep {self.env.current_timestep}/{max_timesteps} - Reward: {reward:.1f}")
                
                if terminated or truncated:
                    break
                
                # Small delay for visualization
                time.sleep(0.1)
            
            progress_bar.progress(1.0)
            status_text.text("Episode completed!")
            st.success(f"Episode completed! Total Reward: {sum(self.reward_history):.1f}")
            
            st.rerun()
            
        except Exception as e:
            st.error(f"Error during episode: {str(e)}")
    
    def _reset_environment(self):
        """Reset the environment."""
        if not self.env:
            return
        
        try:
            obs, info = self.env.reset()
            self.current_observation = obs
            self.episode_history = []
            self.reward_history = []
            self.action_history = []
            
            if hasattr(self.agent, 'reset_episode'):
                self.agent.reset_episode()
            
            st.success("Environment reset!")
            st.rerun()
            
        except Exception as e:
            st.error(f"Error during reset: {str(e)}")
    
    def _render_main_content(self):
        """Render main dashboard content."""
        if not self.env or not self.current_observation is not None:
            return
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs(["Patient Queue", "Resources", "Performance", "Agent Actions"])
        
        with tab1:
            self._render_patient_queue()
        
        with tab2:
            self._render_resources()
        
        with tab3:
            self._render_performance()
        
        with tab4:
            self._render_agent_actions()
    
    def _render_patient_queue(self):
        """Render patient queue table."""
        st.subheader("Patient Queue")
        
        # Get patient data
        patients_data = []
        for i, patient in enumerate(self.env.patients):
            if patient is None:
                continue
            
            # Determine ESI color
            esi_colors = {
                1: "🔴",  # Red
                2: "🟠",  # Orange  
                3: "🟡",  # Yellow
                4: "🟢",  # Green
                5: "🔵"   # Blue
            }
            
            # Format vitals
            vitals_str = []
            vital_names = ["HR", "BP", "SpO2", "RR", "Temp", "GCS"]
            vital_values = [
                patient.vitals.get("hr", "???"),
                f"{patient.vitals.get('bp_sys', '???')}/{patient.vitals.get('bp_dia', '???')}",
                f"{patient.vitals.get('spo2', '???')}%",
                patient.vitals.get("rr", "???"),
                f"{patient.vitals.get('temp', '???')}°F",
                patient.vitals.get("gcs", "???")
            ]
            
            for name, value in zip(vital_names, vital_values):
                if value != "???":
                    vitals_str.append(f"{name}:{value}")
                else:
                    vitals_str.append(f"{name}:???")
            
            patients_data.append({
                "Slot": i,
                "ESI": f"{esi_colors.get(patient.esi_level, '')} {patient.esi_level}",
                "ID": patient.id,
                "Age": patient.age,
                "Complaint": patient.chief_complaint,
                "Status": patient.status,
                "Time in Queue": f"{patient.time_in_queue:.1f} min",
                "Vitals": " | ".join(vitals_str[:3]),  # Show first 3 vitals
                "More Vitals": " | ".join(vitals_str[3:])  # Show remaining vitals
            })
        
        if patients_data:
            df = pd.DataFrame(patients_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No patients in queue")
    
    def _render_resources(self):
        """Render resource utilization."""
        st.subheader("Resource Utilization")
        
        # Create resource metrics
        resources = self.env.resources
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Regular Beds",
                f"{resources['beds_used']}/{resources['beds_used'] + resources['beds_available']}",
                f"{resources['beds_used']/(resources['beds_used'] + resources['beds_available'])*100:.1f}%"
            )
        
        with col2:
            st.metric(
                "ICU Beds",
                f"{resources['icu_beds_used']}/{resources['icu_beds_used'] + resources['icu_beds_available']}",
                f"{resources['icu_beds_used']/(resources['icu_beds_used'] + resources['icu_beds_available'])*100:.1f}%"
            )
        
        with col3:
            st.metric(
                "Ventilators",
                f"{resources['ventilators_used']}/{resources['ventilators_used'] + resources['ventilators_available']}",
                f"{resources['ventilators_used']/(resources['ventilators_used'] + resources['ventilators_available'])*100:.1f}%"
            )
        
        # Resource utilization over time
        if self.episode_history:
            st.subheader("Resource Utilization Over Time")
            
            df_history = pd.DataFrame(self.episode_history)
            
            fig = make_subplots(
                rows=3, cols=1,
                subplot_titles=("Regular Beds", "ICU Beds", "Ventilators"),
                vertical_spacing=0.08
            )
            
            # Regular beds
            fig.add_trace(
                go.Scatter(
                    x=df_history['timestep'],
                    y=[r['beds_used']/(r['beds_used']+r['beds_available']) for r in df_history['resources']],
                    name="Bed Utilization",
                    line=dict(color='blue')
                ),
                row=1, col=1
            )
            
            # ICU beds
            fig.add_trace(
                go.Scatter(
                    x=df_history['timestep'],
                    y=[r['icu_beds_used']/(r['icu_beds_used']+r['icu_beds_available']) for r in df_history['resources']],
                    name="ICU Utilization",
                    line=dict(color='red')
                ),
                row=2, col=1
            )
            
            # Ventilators
            fig.add_trace(
                go.Scatter(
                    x=df_history['timestep'],
                    y=[r['ventilators_used']/(r['ventilators_used']+r['ventilators_available']) for r in df_history['resources']],
                    name="Ventilator Utilization",
                    line=dict(color='green')
                ),
                row=3, col=1
            )
            
            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    def _render_performance(self):
        """Render performance metrics."""
        st.subheader("Performance Metrics")
        
        # Current metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_reward = sum(self.reward_history) if self.reward_history else 0
            st.metric("Total Reward", f"{total_reward:.1f}")
        
        with col2:
            current_reward = self.reward_history[-1] if self.reward_history else 0
            st.metric("Last Reward", f"{current_reward:.1f}")
        
        with col3:
            n_patients = len([p for p in self.env.patients if p is not None])
            st.metric("Patients in Queue", n_patients)
        
        with col4:
            st.metric("Current Timestep", self.env.current_timestep)
        
        # Reward history chart
        if self.reward_history:
            st.subheader("Reward History")
            
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(self.reward_history))),
                    y=self.reward_history,
                    mode='lines+markers',
                    name='Reward',
                    line=dict(color='blue', width=2)
                )
            )
            
            # Add cumulative reward
            cumulative_reward = np.cumsum(self.reward_history)
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(cumulative_reward))),
                    y=cumulative_reward,
                    mode='lines',
                    name='Cumulative Reward',
                    line=dict(color='red', width=2)
                )
            )
            
            fig.update_layout(
                title="Reward Over Time",
                xaxis_title="Timestep",
                yaxis_title="Reward",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def _render_agent_actions(self):
        """Render agent action history."""
        st.subheader("Agent Actions")
        
        if not self.action_history:
            st.info("No actions taken yet")
            return
        
        # Recent actions
        st.subheader("Recent Actions")
        
        recent_actions = self.action_history[-10:]  # Last 10 actions
        action_names = [
            "Wait", "Prioritize", "Assign Bed", "Assign ICU", 
            "Assign Vent", "Order Labs", "Discharge", "Recheck"
        ]
        
        for i, actions in enumerate(recent_actions):
            timestep = len(self.action_history) - len(recent_actions) + i
            
            with st.expander(f"Timestep {timestep}"):
                # Create action summary
                action_counts = {}
                for action in actions:
                    if action not in action_counts:
                        action_counts[action] = 0
                    action_counts[action] += 1
                
                # Display actions
                cols = st.columns(len(action_counts))
                for j, (action, count) in enumerate(action_counts.items()):
                    with cols[j]:
                        st.metric(
                            action_names[action],
                            count,
                            help=f"Action {action}: {action_names[action]}"
                        )
                
                # Show reasoning for LLM agent
                if hasattr(self.agent, 'get_reasoning_trace'):
                    reasoning = self.agent.get_reasoning_trace()
                    if reasoning and timestep < len(reasoning):
                        st.text("LLM Reasoning:")
                        st.text(reasoning[timestep])
    
    def _get_scenario_name(self, seed: int) -> str:
        """Get scenario name for seed."""
        scenarios = {
            0: "Routine Shift",
            1: "Mass Casualty", 
            2: "Silent Deteriorator",
            3: "Resource Crunch",
            4: "Random 1",
            5: "Random 2",
            6: "Random 3", 
            7: "Random 4",
            8: "Random 5",
            9: "Random 6"
        }
        return scenarios.get(seed, f"Scenario {seed}")


def main():
    """Main function to run the dashboard."""
    dashboard = TriageDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
