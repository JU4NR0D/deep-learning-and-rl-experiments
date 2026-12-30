# Deep learning and reinforcement learning experiments

Three controlled comparisons of models and algorithms, each with its limits written down. Team course work for Artificial Intelligence Techniques, Universidad Nacional de Colombia, 2026.

The notebooks are written in Spanish and keep their original outputs, so you can read them without running anything.

## Image classification: does structure beat size?

Same CIFAR-10 split for every model: 45,000 images to train, 5,000 to validate, 10,000 to test. The test set was used once.

| Model | Test accuracy | Macro F1 | Parameters | Train-test gap |
|---|---:|---:|---:|---:|
| CNN | **78.7%** | 0.785 | 1,112,746 | 3.1 points |
| GNN on image patches | 66.8% | 0.666 | **62,730** | 2.1 points |
| MLP | 59.2% | 0.589 | 4,598,666 | 30.6 points |

- The CNN beats the MLP by 19.4 points with a quarter of the parameters.
- The GNN beats the MLP by 7.6 points with 73 times fewer parameters, but trains 3.3 times slower than the CNN.
- McNemar's test on the paired predictions finds all three differences significant.

![Validation accuracy and generalization gap per epoch for the MLP, CNN and GNN](assets/learning_curves.png)

The right panel shows why the MLP stalls: it keeps memorizing the training set while its validation accuracy stops improving.

Notebooks: [CNN vs MLP, with an Optuna search](image-classification/01_cnn_vs_mlp.ipynb) and [GNN vs CNN vs MLP](image-classification/02_gnn_vs_cnn_vs_mlp.ipynb).

The first notebook ran on CPU and reports 74.6% for the CNN. The second retrained the same architecture on a GPU and reached 78.7%. The table uses the second, where all models share hardware and split.

## Reinforcement learning: which agent learns tic-tac-toe best?

Seven agents in PettingZoo, scored against a random opponent and averaged over three starting conditions.

| Agent | Wins | Losses |
|---|---:|---:|
| n-step SARSA, n = 3 | **89.7%** | 3.8% |
| n-step SARSA, n = 5 | 88.9% | 4.0% |
| Q-learning, native reward | 88.1% | **1.9%** |
| n-step SARSA, n = 1 | 85.6% | 7.3% |
| Q-learning, shaped reward | 84.5% | 7.2% |
| PPO, trained against random play | 77.7% | 16.9% |
| PPO, self-play | 65.8% | 32.0% |

On a game this small, exact tables beat a neural policy. Looking three steps ahead won the most games, while plain Q-learning defended best.

Notebook: [tic-tac-toe agents](reinforcement-learning/tic_tac_toe_agents.ipynb).

## What these results do not prove

- Most configurations ran with a single seed, so gaps of one or two points may be noise.
- The PPO agents had a modest compute budget. More training could narrow the difference.
- CIFAR-10 and tic-tac-toe are teaching benchmarks, not production problems.

## Run it

```bash
pip install -r requirements.txt
jupyter lab
```

`01_cnn_vs_mlp.ipynb` reads saved results and a helper module that are not in this repository, so it is here to read. The other two notebooks train from scratch.
