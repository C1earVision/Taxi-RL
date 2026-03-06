import random
import numpy as np
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
from game import TaxiGameEnv

class DQN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class Agent:
    def __init__(self, state_size, action_size, gamma=0.9, epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995, lr=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.n_games = 0

        self.memory = deque(maxlen=100_000)

        self.model = DQN(state_size, 256, action_size)
        self.target_model = DQN(state_size, 256, action_size)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        self.update_target_network()

    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def get_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.randint(0, self.action_size - 1)  
        else:
            state = torch.tensor(state, dtype=torch.float).unsqueeze(0)
            with torch.no_grad():
                q_values = self.model(state)
            return torch.argmax(q_values).item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self, batch_size):
        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(states, dtype=torch.float)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float)
        next_states = torch.tensor(next_states, dtype=torch.float)
        dones = torch.tensor(dones, dtype=torch.float)

        q_values = self.model(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        next_q_values = self.target_model(next_states).max(1)[0]
        target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

        loss = nn.MSELoss()(q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save_model(self, filepath="Taxi_model.pth"):
        """Save the trained model to a file."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'n_games': self.n_games
        }, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath="Taxi_model.pth"):
        """Load a trained model from a file."""
        checkpoint = torch.load(filepath)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.n_games = checkpoint['n_games']
        print(f"Model loaded from {filepath}")

def train(render:bool = True):
    total_score = 0
    record = 0

    env = TaxiGameEnv()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = Agent(state_size, action_size)
    max_n_games = 5

    while agent.n_games < max_n_games:
        state, _ = env.reset()
        state = np.array(state, dtype=np.float32)
        done = False
        score = 0

        while not done:
            action = agent.get_action(state)
            next_state, reward, done, _, _ = env.step(action)
            next_state = np.array(next_state, dtype=np.float32)

            agent.remember(state, action, reward, next_state, done)
            agent.replay(batch_size=64)

            state = next_state
            score += reward
            if render:
                env.render()

        agent.n_games += 1
        agent.decay_epsilon()

        if score > record:
            record = score

        print(f"Game {agent.n_games}, Score {score}, Record {record}")

        total_score += score

        if agent.n_games % 10 == 0:
            agent.update_target_network()
            
    agent.save_model("Taxi_model.pth")

def play(filepath="Taxi_model.pth", num_games=10):
    env = TaxiGameEnv()
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = Agent(state_size, action_size)
    
    agent.load_model(filepath)
    agent.epsilon = 0
    
    games_played = 0
    total_score = 0
    
    while games_played < num_games:
        state, _ = env.reset()
        state = np.array(state, dtype=np.float32)
        done = False
        score = 0
        
        while not done:
            action = agent.get_action(state)
            next_state, reward, done, _, _ = env.step(action)
            next_state = np.array(next_state, dtype=np.float32)
            state = next_state
            score += reward
            env.render()
        
        games_played += 1
        total_score += score
        print(f"Game {games_played}, Score {score}")
    
    print(f"\nAverage Score: {total_score / num_games}")
    env.close()


if __name__ == "__main__":
    # train(False)
    play()
