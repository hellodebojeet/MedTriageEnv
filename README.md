# MedTriageEnv: AI-Driven Emergency Room Triage Environment

A reinforcement learning environment for training and evaluating AI agents in emergency department triage scenarios. Built with the OpenAI Gym interface and focused on realistic patient simulation with uncertainty and resource constraints.

## Overview

MedTriageEnv simulates the complex decision-making process of emergency room triage, where AI agents must prioritize patients, allocate limited resources (beds, ICU, ventilators), and make critical decisions under time pressure and incomplete information.

### Key Features

- **Realistic Patient Simulation**: Dynamic patient generation with vital signs, chief complaints, and deterioration models
- **Uncertainty & Missing Data**: Simulates real-world ER conditions with incomplete patient information
- **Resource Management**: Limited beds, ICU beds, and ventilators create resource allocation challenges
- **Safety-First Rewards**: Weighted reward system that heavily penalizes missing critical patients
- **Multiple Agent Types**: Random, rule-based, and LLM-powered agents
- **Comprehensive Benchmarking**: Standardized scenarios and performance metrics
- **Interactive Dashboard**: Real-time visualization with Streamlit
- **REST API**: FastAPI server for remote interaction

## Project Structure

```
medtriageenv/
├── env/                    # Core environment components
│   ├── __init__.py
│   ├── triage_env.py       # Main Gym environment
│   ├── patient.py          # Patient data model
│   ├── deterioration.py    # Silent deterioration engine
│   ├── uncertainty.py      # Missing data/noise injection
│   └── reward.py          # Reward + safety penalty logic
├── data/                   # Data layer
│   ├── __init__.py
│   ├── synthetic_generator.py # Procedural patient generation
│   └── mimic_loader.py     # MIMIC-III data parser
├── agents/                 # AI agents
│   ├── __init__.py
│   ├── random_agent.py      # Random baseline
│   ├── rule_based_agent.py  # ESI-protocol baseline
│   └── llm_agent.py       # GPT-4o/Claude wrapper
├── benchmark/              # Evaluation framework
│   ├── __init__.py
│   ├── run_benchmark.py    # Benchmark runner
│   └── leaderboard.py     # Performance ranking
├── api/                    # REST API
│   ├── __init__.py
│   └── server.py          # FastAPI endpoints
├── dashboard/              # Web interface
│   ├── __init__.py
│   └── app.py             # Streamlit dashboard
└── tests/                  # Test suite
    ├── __init__.py
    └── test_env.py         # Core component tests
```

## 🚀 Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd MedTriageEnv
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables** (for LLM agent):
```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Basic Usage

```python
import medtriageenv

# Create environment
env = medtriageenv.TriageEnv()
obs, info = env.reset()

# Create agent
agent = medtriageenv.RuleBasedAgent(env.action_space)

# Run episode
done = False
while not done:
    action = agent.select_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    
    env.render()  # Show current state
```

## Environment Details

### Patient Model

Each patient includes:
- **Demographics**: Age, chief complaint (20 categories)
- **Vitals**: Heart rate, blood pressure, SpO2, respiratory rate, temperature, GCS
- **Clinical Data**: ESI level (1-5), acuity score, deterioration rate
- **Status**: Waiting, in treatment, admitted, discharged, critical, deceased

### Action Space

For each patient slot (0-11), agents can:
- `0`: Wait (no action)
- `1`: Prioritize (move to front)
- `2`: Assign to regular bed
- `3`: Assign to ICU bed
- `4`: Assign ventilator
- `5`: Order labs
- `6`: Discharge (low acuity)
- `7`: Request recheck (re-observe vitals)

### Observation Space

- **Patient Queue**: 12×35 matrix (patients × features)
  - 7 normalized vitals (-1 if missing)
  - 20 one-hot chief complaints
  - Normalized time in queue
  - 6 one-hot status encoding
  - Noisy acuity hint
- **Resources**: 6-dimensional vector (bed/ICU/vent usage and availability)
- **Time**: Normalized simulation time
- **Timestep**: Current timestep number

### Reward System

Weighted reward encouraging safety-first triage:
- **+10**: ESI-1/2 prioritized within 15 minutes
- **+5**: Correct bed assignment matching acuity
- **+2**: Appropriate discharge (ESI-4/5)
- **-20**: ESI-1 deterioration while waiting
- **-50**: Patient death from delayed care
- **-3**: Unnecessary ICU assignment
- **-1**: Idle critical resources while ESI-1 waits
- **-0.5**: Unnecessary lab orders

**Safety Multiplier**: 0.5× total episode reward if any ESI-1 patient dies

## Agents

### Random Agent
Uniform random valid action selection. Serves as performance baseline.

### Rule-Based Agent
Implements ESI triage protocol:
- Always prioritizes ESI-1 > ESI-2 > ESI-3 > ESI-4 > ESI-5
- Orders labs for missing vitals
- Assigns ICU only to ESI-1 patients
- Target performance: ≥0.6 MTS on standard scenarios

### LLM Agent
Uses GPT-4o/Claude with chain-of-thought prompting:
- Converts observation to natural language
- Applies clinical reasoning
- Returns structured JSON actions
- Logs reasoning traces for analysis

## Scenarios

10 predefined scenario seeds for reproducible testing:

| Seed | Name | Difficulty | Description |
|------|------|------------|-------------|
| 0 | Routine Shift | Easy | Mix of ESI 2-4 patients |
| 1 | Mass Casualty | Hard | 8 ESI-1/2 arrivals |
| 2 | Silent Deteriorator | Medium | 1 ESI-2 disguised as ESI-4 |
| 3 | Resource Crunch | Hard | 2 vents, 10 patients needing O2 |
| 4-9 | Random | Varying | Random with fixed difficulty |

## Benchmarking & Leaderboard

### MedTriage Score (MTS)

Composite performance metric:
```
MTS = 0.4 × Safety + 0.3 × Efficiency + 0.2 × Resource + 0.1 × Throughput
```

- **Safety**: 1 - (deaths + critical_missed) / total_critical
- **Efficiency**: Wait time and reward metrics
- **Resource**: Balanced resource utilization
- **Throughput**: Patients processed per timestep

### Running Benchmarks

```bash
# Run full benchmark suite
python -m medtriageenv.benchmark.run_benchmark

# Generate leaderboard
python -m medtriageenv.benchmark.leaderboard benchmark_results_*.json
```

## Web Interface

### Next.js Frontend Dashboard
Launch modern React dashboard:
```bash
cd medtriageenv/frontend
npm run dev
```

Features:
- **Modern UI**: Built with shadcn/ui components and Tailwind CSS
- **Real-time Data**: Live patient queue, resource tracking, and metrics
- **Interactive Controls**: Patient prioritization, lab orders, admission actions
- **Responsive Design**: Works on all screen sizes with mobile-first approach
- **Animations**: Smooth Framer Motion animations and transitions
- **TypeScript**: Full type safety and IntelliSense support

### Streamlit Dashboard (Legacy)
Launch original dashboard:
```bash
streamlit run medtriageenv/dashboard/app.py
```

### API Server
Start FastAPI server:
```bash
python -m medtriageenv.simple_api_server
```

Key endpoints:
- `POST /env/reset` - Reset environment with patient initialization
- `GET /health` - Health check and API status
- `POST /env/step` - Execute triage actions
- `GET /env/state` - Current ER state and resources

## Testing

Run the test suite:
```bash
pytest medtriageenv/tests/ -v
```

With coverage:
```bash
pytest medtriageenv/tests/ --cov=medtriageenv --cov-report=html
```

## 🚀 Recent Improvements (2026)

### Frontend Enhancements
- **Modern UI**: Upgraded to Next.js with shadcn/ui components
- **Real-time Dashboard**: Interactive patient queue with live metrics
- **Responsive Design**: Mobile-first approach with Tailwind CSS
- **TypeScript Support**: Full type safety and IntelliSense
- **Animations**: Smooth Framer Motion transitions
- **API Integration**: Connected to FastAPI backend with proper error handling

### Backend Optimizations
- **Simplified API Server**: Fixed import issues and CORS configuration
- **Authentication**: API key-based security with proper headers
- **Error Handling**: Comprehensive error responses and logging
- **Performance**: Optimized patient data processing

### Current Status
- ✅ **Frontend**: Running on http://localhost:3001 (Next.js)
- ✅ **Backend**: Running on http://localhost:8000 (FastAPI)
- ✅ **Dashboard**: Modern React interface with real-time updates
- ✅ **Components**: shadcn/ui integration completed

### Next Steps
1. **Chart Integration**: Add recharts for data visualization
2. **Real-time Updates**: WebSocket connection for live data
3. **Mobile Optimization**: Enhanced responsive design
4. **Testing**: Comprehensive test coverage

## Advanced Usage

### Custom Scenarios

```python
from medtriageenv.data.synthetic_generator import SyntheticPatientGenerator

generator = SyntheticPatientGenerator(seed=42)
patients = generator.generate_scenario_patients(scenario_seed=1, n_patients=15)
```

### Custom Agents

```python
class CustomAgent:
    def __init__(self, action_space):
        self.action_space = action_space
    
    def select_action(self, observation):
        # Your custom logic here
        return actions
    
    def predict(self, observation, deterministic=True):
        return self.select_action(observation)
```

### MIMIC-III Integration

```python
from medtriageenv.data.mimic_loader import MIMICLoader

loader = MIMICLoader(data_dir="/path/to/mimic/")
if loader.is_available():
    patients = loader.extract_triage_patients(n_patients=1000)
```

## Research Applications

MedTriageEnv supports research in:
- **Reinforcement Learning**: Complex decision-making under uncertainty
- **Clinical AI**: Safe deployment in high-stakes environments
- **Resource Allocation**: Optimal scheduling under constraints
- **Human-AI Collaboration**: Decision support systems
- **Fairness & Bias**: Equity in emergency care

## Citation

If you use MedTriageEnv in your research, please cite:

```bibtex
@software{medtriageenv,
  title={MedTriageEnv: AI-Driven Emergency Room Triage Environment},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/MedTriageEnv}
}
```

## Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd MedTriageEnv

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

- **Documentation**: [Full documentation](https://medtriageenv.readthedocs.io/)
- **Issues**: [GitHub Issues](https://github.com/your-repo/MedTriageEnv/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/MedTriageEnv/discussions)

## Acknowledgments

- MIMIC-III dataset for realistic patient data patterns
- OpenAI Gym for RL environment standards
- ESI Triage Protocol guidelines
- Emergency medicine clinicians for domain expertise

---

**Medical Disclaimer**: This environment is for research purposes only and should not be used for actual clinical decision-making.
