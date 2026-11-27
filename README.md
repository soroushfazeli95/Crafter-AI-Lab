# Crafter AI Lab

**How does a reinforcement learning agent change its behavior when it can predict the consequences of its actions?**

Crafter AI Lab is a Colab-based research project in [Crafter](https://github.com/danijar/crafter), a procedurally generated survival environment. The project studies a two-way feedback loop. An agent's actions determine the experience a world model learns from. In turn, the model's predictions can help the agent choose actions, changing the experience it collects next.

The repository includes a trained PPO baseline experiment, a pipeline for recording its gameplay, and a notebook for training an action-conditioned world model. Using the model to select actions is the next experiment.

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
