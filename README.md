# 🚕 Taxi RL — DQN Reinforcement Learning

A reinforcement learning project where an AI-powered taxi agent learns to **pick up passengers** and **deliver them to their destination** using a Deep Q-Network (DQN).

| Element | Visual | Description |
|---------|--------|-------------|
| **Taxi** | 🟦 Blue square | The agent navigating the grid |
| **Passenger** | 🟥 Red square | Pick-up target |
| **Destination** | 🟢 Green triangle | Drop-off target |

The taxi alternates between picking up passengers (red square) and delivering them to destinations (green triangle), earning points for each successful interaction while avoiding wall collisions.

---

## 🎮 How It Works

1. The taxi spawns at the center of the grid.
2. A **red square** (passenger) appears at a random location — the taxi must navigate to it.
3. Upon reaching the passenger, a **green triangle** (destination) appears — the taxi delivers the passenger there.
4. The cycle repeats, and the score increments with each successful pickup/delivery.
5. The game ends if the taxi collides with the boundaries.

---

## 🧠 DQN Agent

The agent uses a **Deep Q-Network** with experience replay and a target network for stable training.

### Architecture

```
Input (11) → Dense(256, ReLU) → Dense(256, ReLU) → Output (3)
```

### State Space (11 features)
- **Danger detection** — straight, right, left
- **Current direction** — right, left, up, down
- **Target location** — right, left, up, down (relative to taxi)

### Action Space (3 actions)
| Action | Description |
|--------|-------------|
| `0` | Continue straight |
| `1` | Turn right |
| `2` | Turn left |

### Hyperparameters
| Parameter | Value |
|-----------|-------|
| Learning Rate | 0.001 |
| Discount Factor (γ) | 0.9 |
| Epsilon Start | 1.0 |
| Epsilon End | 0.01 |
| Epsilon Decay | 0.995 |
| Replay Buffer | 100,000 |
| Batch Size | 64 |

---

## 📁 Project Structure

```
Taxi game/
├── game.py            # Game environment (Gymnasium + Pygame)
├── agentDQN.py        # DQN agent, training & inference
├── Taxi_model.pth     # Pre-trained model weights
├── arial.ttf          # Font for score display
├── test.ipynb         # Testing notebook
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install gymnasium pygame numpy torch
```

### Train the Agent

```python
from agentDQN import train
train(render=True)   # Set to False for faster headless training
```

### Run the Trained Agent

```python
from agentDQN import play
play(filepath="Taxi_model.pth", num_games=10)
```

Or simply run:

```bash
python agentDQN.py
```

---

## 🛠️ Built With

- **[Pygame](https://www.pygame.org/)** — Game rendering
- **[Gymnasium](https://gymnasium.farama.org/)** — RL environment interface
- **[PyTorch](https://pytorch.org/)** — Neural network & training
- **[NumPy](https://numpy.org/)** — Numerical operations
