# Autonomous Energy Control using Deep Q-Learning

**AI Use Cases — Group Project 3**

A reinforcement learning project using PyTorch and Gymnasium's `MountainCar-v0` environment. The goal is to train an agent to reach the top of a hill by learning from its own experience instead of following a fixed driving rule.

Our trained Deep Q-Network (DQN) reached the goal in **100 out of 100 independent test episodes**, compared with 0 out of 100 for a random agent. It also reduced the average episode length by **34.48%**.

## 1. Problem Overview

In MountainCar, a car starts near the bottom of a valley. Its engine is not powerful enough to drive directly up the hill. The agent must learn to move back and forth, build momentum and reach the goal on the right.

This problem illustrates an important idea in autonomous energy control: an action that seems unhelpful in the short term can lead to a better outcome later. The simulation is a simplified analogy for energy management, not a real battery or industrial energy system.

| Environment component | Description |
| --- | --- |
| Environment | `MountainCar-v0` |
| State | Car position and velocity |
| Actions | Push left (0), no push (1), push right (2) |
| Reward | -1 for each step, including the final step |
| Goal | Reach the goal position on the right hill |
| Episode limit | 200 steps |

A higher (less negative) total reward means the agent used fewer steps. An episode is successful only if the goal is reached, not simply because the time limit is reached.

![MountainCar environment](results/environment_track.png)

## 2. Project Workflow

The project is divided into three connected stages:

| Stage | Notebook | Purpose |
| --- | --- | --- |
| 01 — Environment | [01_environment_Manikanta.ipynb](notebooks/01_environment_Manikanta.ipynb) | Explore the environment and measure a random-agent baseline over 100 episodes. |
| 02 — DQN training | [02_DQN_Sandeep.ipynb](notebooks/02_DQN_Sandeep.ipynb) | Implement, train and validate the DQN; save the best model. |
| 03 — Evaluation | [03_evaluation_Kevin.ipynb](notebooks/03_evaluation_Kevin.ipynb) | Evaluate the saved model on 100 held-out episodes, compare policies and discuss deployment, monitoring and ethics. |

## 3. DQN Implementation

The DQN is implemented directly in PyTorch. It predicts one Q-value for each possible action, representing the expected discounted future reward of taking that action in the current state.

```text
State (position, velocity)
          |
   Input normalization
          |
   Linear (2 -> 64) + ReLU
          |
   Linear (64 -> 64) + ReLU
          |
   Linear (64 -> 3)
          |
   Q-values for 3 actions
```

The network has 4,547 trainable parameters. It uses experience replay to learn from randomly sampled past interactions, a target network to improve training stability, and an epsilon-greedy strategy to balance exploration and exploitation. Adam, Huber loss and gradient clipping are used for optimization.

### Training settings

| Hyperparameter | Value |
| --- | ---: |
| Training episodes | 600 |
| Learning rate | 0.001 |
| Discount factor (gamma) | 0.99 |
| Batch size | 64 |
| Replay buffer capacity | 50,000 |
| Minimum replay size | 1,000 |
| Optimization frequency | Every 4 steps |
| Target network update | Every 500 steps |
| Epsilon (start / minimum) | 1.0 / 0.05 |
| Epsilon decay factor | 0.985 |
| Random seed | 42 |
| Reward shaping | Disabled |

The best checkpoint is selected using 20 separate validation seeds every 25 training episodes. The final test seeds are not used for training or checkpoint selection.

![DQN learning curve](results/learning_curve.png)

The training run collected 105,215 environment steps. The best validation checkpoint was saved at episode 550, with 100% validation success and an average reward of -140.10.

## 4. Final Results

Both the random agent and the trained DQN were evaluated on the same 100 held-out reset seeds (20000–20099), using the original rewards and the same episode limit. The DQN used greedy action selection, with no exploration or weight updates.

| Metric | Random agent | Trained DQN |
| --- | ---: | ---: |
| Test episodes | 100 | 100 |
| Successful episodes | 0 | **100** |
| Success rate | 0% | **100%** |
| Average reward | -200.00 | **-131.04** |
| Average steps | 200.00 | **131.04** |
| Fastest successful episode | N/A | **85 steps** |
| 95% success-rate confidence interval | 0–3.70% | 96.30–100% |

The trained agent improved the average reward by 68.96 and reduced the average episode length by 34.48%. The independently reproduced random baseline also matched the original baseline results for seeds, rewards, steps and success.

![Evaluation comparison](results/evaluation_comparison.png)

Mean DQN action-selection latency was approximately 0.44 ms, with a 95th-percentile latency of 1.02 ms on the evaluation computer. These timings are hardware-dependent.

Detailed results: [evaluation summary](results/evaluation_summary.json), [comparison CSV](results/evaluation_comparison.csv), [training summary](results/training_summary.json) and [success-rate curve](results/success_rate.png).

## 5. Technologies

- Python 3.12
- PyTorch (CPU) — neural network and DQN training
- Gymnasium — MountainCar simulation
- NumPy and Pandas — numerical operations and experiment data
- Matplotlib and Seaborn — visualizations
- Jupyter and VS Code — notebook development
- uv — Python environment and dependency management
- Git and GitHub — version control and group collaboration

## 6. Repository Structure

```text
autonomous-energy-control/
├── notebooks/
│   ├── 01_environment_Manikanta.ipynb
│   ├── 02_DQN_Sandeep.ipynb
│   └── 03_evaluation_Kevin.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dqn.py
│   └── replay_buffer.py
├── models/
│   ├── dqn_model.pth
│   └── dqn_config.json
├── results/                  # CSV data, JSON summaries and plots
├── docs/
│   ├── environment_handoff.md
│   ├── dqn_handoff.md
│   ├── evaluation_handoff.md
│   └── system_architecture.png
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## 7. Setup Instructions

### Prerequisites

Install [Git](https://git-scm.com/downloads), [uv](https://docs.astral.sh/uv/getting-started/installation/) and [VS Code](https://code.visualstudio.com/). In VS Code, install the Microsoft Python and Jupyter extensions. A dedicated GPU is not required.

On Windows, uv can be installed from PowerShell if needed:

```powershell
winget install --id astral-sh.uv -e
```

Restart the terminal after installation.

### Step 1 — Clone the repository

```bash
git clone https://github.com/hidella-sand/autonomous-energy-control.git
cd autonomous-energy-control
```

### Step 2 — Install Python and project dependencies

Run the following commands from the repository root:

```bash
uv python install 3.12
uv sync --locked
```

uv creates the `.venv` virtual environment and installs the dependencies from `uv.lock`, including the CPU version of PyTorch. There is no need to install packages one by one.

### Step 3 — Verify the installation

```bash
uv run python -c "import torch; import gymnasium as gym; print('PyTorch:', torch.__version__); print('Gymnasium:', gym.__version__)"
```

The recorded experiments used PyTorch `2.15.0+cpu` and Gymnasium `1.4.0`.

### Step 4 — Open the project

```bash
code .
```

Alternatively, open the repository folder in VS Code manually. Open a notebook and choose **Select Kernel → Python Environments**, then select the Python 3.12 interpreter from the project's `.venv` folder.

For Windows, the interpreter is `.venv/Scripts/python.exe`. On Linux or macOS, it is `.venv/bin/python`. Manual environment activation is not required when using `uv run` or the correct notebook kernel.

## 8. How to Run the Project

### Option A — Evaluate the existing trained model (recommended)

The trained model and original experiment outputs are already included in the repository. No retraining is required to inspect the results or run the evaluation.

1. Open `notebooks/03_evaluation_Kevin.ipynb`.
2. Select the project's `.venv` kernel.
3. Click **Run All**.
4. Review the notebook outputs and the generated evaluation files in `results/`.

The notebook loads `models/dqn_model.pth`, runs 100 DQN test episodes, reproduces the random baseline and generates the comparison and monitoring results.

### Option B — Reproduce the full experiment

Run all cells in the following notebooks, in order, using the same `.venv` kernel:

1. `01_environment_Manikanta.ipynb` — generates environment and random baseline results.
2. `02_DQN_Sandeep.ipynb` — trains the DQN for 600 episodes and saves the best checkpoint.
3. `03_evaluation_Kevin.ipynb` — evaluates the saved checkpoint and compares the two policies.

Training is the longest step. It runs on CPU and reports progress every 25 episodes. Exact results can vary across hardware and software environments, even with fixed seeds.

**Note:** Running the notebooks writes results to `results/`. Retraining also replaces the saved model in `models/`. Use a separate clone or back up the original outputs if you want to preserve the published experiment.

### Alternative — Run in a browser with Jupyter

From the repository root, run:

```bash
uv run jupyter notebook
```

Open the required notebook in the browser and run its cells using the project environment.

## 9. Proposed System Architecture and Safety

The project includes a proposed architecture for transferring the idea to an industrial control system. It separates offline training, model validation, approved model deployment, real-time monitoring and safety controls.

![Proposed system architecture](docs/system_architecture.png)

The evaluation notebook demonstrates monitoring using a rolling window of 20 episodes, a minimum success rate of 90% and a maximum mean episode length of 170 steps. No alert windows were triggered in the recorded test. These thresholds are illustrative, not certified industrial safety requirements.

The design also considers reward hacking, unsafe exploration, operational failures and the need for human override. A real system would require independent safety constraints, fallback control, additional validation and controlled deployment.

## 10. Limitations

- The model was tested in a simulator, not on physical equipment. No real energy savings were measured.
- DQN training performance fluctuated, which is why the best validation checkpoint was saved instead of simply using the last episode.
- A 100% success rate across 100 test episodes does not guarantee success under every possible condition.
- The random agent is a simple baseline. Further work could compare against stronger control methods and repeat training with different random seeds.

## 11. Team Contributions

| Team member | Main responsibility |
| --- | --- |
| [Manikanta](https://github.com/Manikanta679) | Environment exploration and random-agent baseline |
| [Sandeep](https://github.com/hidella-sand) | DQN implementation, training, validation and model export |
| [Kevin](https://github.com/kevinluke) | Independent evaluation, performance comparison, system architecture, monitoring and ethics |

## 12. References

- [Gymnasium — MountainCar environment](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
- [PyTorch — Reinforcement Learning (DQN) tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)
- [Mnih et al. (2015) — Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)
- [uv documentation](https://docs.astral.sh/uv/)

This repository is an academic reinforcement learning project for the AI Use Cases module. It is not a production-ready energy controller.
