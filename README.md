# Scenic Driving Scenarios

**Data-Driven Generation and Evaluation of Autonomous Driving Scenarios**

## Overview

This project focuses on the development of a scenario generation and evaluation pipeline for autonomous driving simulations using the Scenic framework.

The system uses a dataset of previously executed Scenic scenarios to train a Conditional Variational Autoencoder (CVAE), which generates new scenario configurations. These configurations are reconstructed and executed within Scenic to evaluate their feasibility, validity, diversity, and effectiveness in identifying potential driving failures.

The implementation is organized into multiple development phases, covering scenario preparation, data processing, model training, scenario generation, simulation execution, and evaluation.

The objective is to extend conventional scenario sampling through a data-driven approach capable of generating new configurations and generalizing to previously unseen scenario templates.

## System Workflow

The project follows a structured development pipeline:

1. **Scenario Collection:** Gather and organize previously executed Scenic scenarios.
2. **Data Processing:** Extract and prepare scenario parameters for model training.
3. **Model Training:** Train a Conditional Variational Autoencoder using the prepared dataset.
4. **Scenario Generation:** Generate new scenario configurations from the trained model.
5. **Scenario Reconstruction:** Convert generated parameters into executable Scenic scenarios.
6. **Simulation Execution:** Build and execute the generated scenarios.
7. **Evaluation:** Assess scenario validity, diversity, and effectiveness in identifying driving failures.

## Experimental Results

The evaluation demonstrates that the trained model can generate valid scenarios for templates not encountered during training.

Key results include:

| Evaluation Metric | Result |
|---|---:|
| Scenario build success rate | ~98% |
| Scenario validity rate | ~90% |
| Additional driving failures detected | ~7% |

The generated scenarios achieve a validity rate comparable to Scenic's random sampling approach while identifying approximately 7% more driving failures, with near misses accounting for most of the additional detections.

## Repository Structure

```text
template/
│
├── phase2/
├── phase3/
├── phase4/
├── phase5/
├── phase6/
├── phase7/
├── phase8/
├── phase9/
├── phase10/
├── phase11/
├── phase12/
├── phase13/
├── phase14/
│
├── S14_Scenes/
├── scenarios/
├── scenic-driving-scenarios.py
│
├── README.md
├── .gitignore
└── .gitattributes
```

### Main Components

- **phase2 – phase14:** Development stages containing scripts, implementations, and resources associated with different project phases.
- **S14_Scenes:** Scene definitions and supporting simulation resources associated with the GAN-based implementation.
- **scenarios:** Scenic scenario definitions and related resources used in the scenario generation and evaluation workflow.
- **scenic-driving-scenarios.py:** Main Python script associated with the project.

## Technologies & Tools

- **Python** – Implementation, data processing, and automation.
- **Scenic** – Scenario specification and simulation environment.
- **Conditional Variational Autoencoder (CVAE)** – Generation of new scenario configurations.
- **Git & GitHub** – Version control and source code management.

## Getting Started

### Requirements

- Python 3.x
- Git
- Scenic and its dependencies
- Additional Python libraries required by the implementation

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/chorshanbieva2003-hash/template.git
```

**2. Navigate to the project directory**

```bash
cd template
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment**

Windows (Git Bash):

```bash
source venv/Scripts/activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

*Note: Dependencies and execution procedures may vary between development phases.*

## Future Development

Potential extensions include:

- Integration with a real autonomous driving agent for scenario evaluation.
- Extending scenario parameterization to include other traffic participants.
- Incorporating invalid simulation executions into the training dataset.
- Expanding evaluation across additional scenario templates, random seeds, and model configurations.

## Project Background

Originally developed as a thesis research project, this repository documents the engineering and implementation of a data-driven autonomous driving scenario generation pipeline.

It brings together simulation resources, data processing, generative modeling, and execution-based evaluation in a structured development environment.

## Author

**Aisha**

GitHub: [@chorshanbieva2003-hash](https://github.com/chorshanbieva2003-hash)

---

*Autonomous Driving Simulation | Scenario Generation | Generative AI*
