# The Curious CartPole: Balancing with Deep Q-Learning

Computational Cognitive Science, Fall 2026 (Prof. Alaa E. Abdel-Hakim)

**Team:** [add names and IDs here]

This project trains a Deep Q-Network (DQN) agent to solve the **CartPole-v1** environment from Gymnasium. The agent has to keep a pole balanced on a moving cart by pushing the cart left or right. It learns only from states, actions and rewards, without knowing the physics.

![Trained agent](cartpole_trained.gif)

## Main result

| Agent | Mean reward | Notes |
|---|---|---|
| Random | 23.4 | 100 episodes |
| DQN (best validation checkpoint) | **489.5 ± 51.5** | 100 unseen test episodes, minimum 208 |

CartPole-v1 is considered solved at an average reward of 475, so the task is solved. The maximum reward per episode is 500.

## What is in this repository

| File | Description |
|---|---|
| `Curious_CartPole_DQN.ipynb` | The full project notebook (Stages 1 to 5 and the TD-error analysis) |
| `requirements.txt` | Python libraries needed to run the notebook |
| `cartpole_dqn.pth` | Saved weights of the trained network (best validation checkpoint) |
| `cartpole_trained.gif` | Animation of the trained agent |
| `stage5_results.json` | Numbers from the hyperparameter, architecture and exploration experiments |
| `Curious_CartPole_Report.docx` | The project report |

## How to run

You need Python 3.9 or newer.

1. Download or clone the repository:
   ```
   git clone <repository-link>
   cd <repository-folder>
   ```
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Start Jupyter and open the notebook:
   ```
   jupyter notebook
   ```
   Then open `Curious_CartPole_DQN.ipynb` and choose **Kernel > Restart & Run All**.

You can also upload the notebook to Google Colab. In that case, run the first (commented) install cell after removing the `#`.

### Running time

| Part | Approximate time on a normal CPU |
|---|---|
| Stages 1 to 4 (main training and analysis) | A few minutes (the main training took about 76 seconds in our run) |
| Stage 5 (all experiments) | About 20 to 30 minutes |

The notebook runs on CPU, no GPU is needed.

## Notebook structure

1. **Stage 1:** Environment setup, MDP description and the random-agent baseline.
2. **Stage 2:** Replay buffer, Q-network and epsilon-greedy action selection.
3. **Stage 3:** Bellman update, target network, training loop and validation. The main training run and the final test are here.
4. **Stage 4:** Learning curves, policy visualization, GIF of the trained agent, saving and loading the model.
5. **Stage 5:** Experiments on learning rate, hidden size, replay buffer size, network architecture and epsilon decay, followed by a summary of the results.
6. **TD error:** Distribution of the TD error of the trained agent and its link to dopamine prediction errors.

## Method in short

- Two hidden layers of 128 units (ReLU), Adam optimizer with learning rate 1e-3, Huber loss, gradient clipping at 1.0.
- Replay buffer of 50,000 transitions, batch size 64, discount factor 0.99.
- Target network copied every 500 environment steps.
- Epsilon-greedy exploration, epsilon from 1.0 down to 0.01 (exponential decay).
- Only `terminated` is stored as the done flag, because reaching the 500-step limit is a time limit and not a real failure.
- **Train / validation / test split by seeds:** validation uses fixed seeds starting at 10,000 and is used to pick the best checkpoint. The final test uses seeds starting at 20,000, which are never used during training.

## Notes

- **Random seeds:** the main run uses seed 42, and the Stage 5 experiments use seed 0 with one run per setting. Results can change slightly from machine to machine and between library versions, so small differences from the report numbers are normal.
- **Training is not perfectly stable.** The validation reward can reach 500 and then drop again. This is why the notebook keeps the checkpoint with the best validation score and not the last network.
- The Stage 5 experiments use a single seed, so small differences between settings should not be taken as real effects. The report discusses this in more detail.
- If the GIF cell fails, make sure `pygame` is installed (it comes with `gymnasium[classic-control]`).

## References

- Mnih et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518.
- Schultz, Dayan and Montague (1997). A neural substrate of prediction and reward. *Science*, 275.
- Sutton and Barto (2018). *Reinforcement Learning: An Introduction*.
