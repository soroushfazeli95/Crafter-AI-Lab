# Crafter AI Lab

**How do different kinds of agents behave in the same world, and what can they learn from one another?**

Crafter AI Lab is a Colab-based research project for comparing how different agents explore, survive, and learn skills in [Crafter](https://github.com/danijar/crafter), a procedurally generated survival environment. It explores how agents learn from rewards, demonstrations, and language instructions, and how a learned world model can help them choose actions.

The repository includes a trained PPO baseline experiment, a pipeline for recording its gameplay, and a notebook for training an action-conditioned world model. Model-guided action selection, imitation learning, and vision–language–action policies are planned experiments.

## How the approaches fit together

| Approach | Role in Crafter |
| --- | --- |
| **Reinforcement learning (RL)** | Learn a policy from game rewards. PPO provides the first learned baseline and generates gameplay for training the world model. |
| **Imitation learning (IL)** | Learn from demonstrations, then test whether that policy gives RL a better starting point for skills that are hard to discover through exploration. |
| **Vision–language–action (VLA)** | Choose game actions from visual observations and a language goal, such as “collect wood and craft a pickaxe.” Test whether a policy can act on new instructions in unseen worlds. |
| **World models** | Predict what could happen after candidate actions. An RL, imitation, or VLA policy could use those predictions to look ahead. The resulting gameplay can then provide new training data for the model. |

## Results so far

A convolutional PPO policy trained for **999,936 environment steps** outperformed a uniform random policy on the same 20 evaluation world seeds. Each evaluation episode had a 1,000-step cap.

| Metric | Mean PPO improvement over random |
| --- | ---: |
| Episode reward | **+1.30** |
| Distinct achievements unlocked per episode | **+1.30** |

These are paired averages from one training run. The notebooks also report per-achievement success rates, so aggregate gains can be traced back to specific behaviors.

## Experiments

| Notebook | What it does | Colab |
| --- | --- | --- |
| [01 · Crafter setup](Notebooks/01_crafter_setup.ipynb) | Inspect the agent's observation and watch a random policy act in the live viewer. | [Open](https://colab.research.google.com/github/soroushfazeli95/Crafter-AI-Lab/blob/main/Notebooks/01_crafter_setup.ipynb) |
| [02 · PPO baseline](Notebooks/02_crafter_ppo.ipynb) | Train and evaluate PPO, compare it with random, and optionally run near 1 million steps with checkpointing and data collection. | [Open](https://colab.research.google.com/github/soroushfazeli95/Crafter-AI-Lab/blob/main/Notebooks/02_crafter_ppo.ipynb) |
| [03 · Dataset audit](Notebooks/03_crafter_dataset_audit.ipynb) | Check episode boundaries and frame–action alignment, inspect action coverage, and save a reproducible split by whole episode. | [Open](https://colab.research.google.com/github/soroushfazeli95/Crafter-AI-Lab/blob/main/Notebooks/03_crafter_dataset_audit.ipynb) |
| [04 · World model](Notebooks/04_crafter_world_model.ipynb) | Train a PyTorch model to predict the next frame from the current frame and action. Compare one-step predictions and five-step rollouts with a copy-frame baseline. | [Open](https://colab.research.google.com/github/soroushfazeli95/Crafter-AI-Lab/blob/main/Notebooks/04_crafter_world_model.ipynb) |

### Run the project

1. Open notebook 01 in a CPU Colab runtime for a quick demo. The same live viewer can display trained policies.
2. Run notebook 02 for the random and PPO comparison. To collect a dataset, enable `RUN_LONG_RUN` after the 102,400-step checkpoint is available. The long run saves checkpoints and sampled episodes to Google Drive and resumes from the latest saved checkpoint.
3. Run notebook 03 to audit the recorded episodes and write `world_model_episode_split.csv`. Then run notebook 04 in a GPU runtime to train and evaluate the world model.

The dataset uses Crafter's native **64 × 64 RGB observations**. An episode with `T` actions stores `T + 1` frames, along with rewards and separate flags for death and time limits. The Drive run folder holds compressed episode shards, model checkpoints, evaluation CSVs, and the split manifest. GitHub hosts the code and notebooks.

## Next experiment

Compare the PPO policy with a version that uses the learned model to look ahead before acting. Evaluate both on the same held-out worlds and measure whether model guidance changes achievement success, exploration, or survival. Then compare the trajectories collected by each agent to see how those behavior changes affect the data available for training the next world model.
