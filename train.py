""" Train a RL model to learn Yahtzee """

"""
TODO:
- Think about what it could mean to include the potential scores as part of the observation
- Parallelize to run multiple games at once, averaging gradients over games
- Log the average policy entropy to see if the agent keeps exploring or swings around too much
- Try actor-critic and PPO
"""

import torch
import torch.nn as nn

from game import YahtzeeEnv
from game import rolls_per_turn

torch.manual_seed(42)

gamma = 1.0 # 0-1. Lower number (e.g., 0.99) favors present rewards over future
n_obs = 22
n_moves = 45
max_iters = 10000
batch_size = 16
lr = 1e-3
device = "cuda" if torch.cuda.is_available() else "cpu"

class YahtzeeRL(nn.Module):

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_moves)
        )

    def forward(self, obs):
        x = torch.tensor(obs, dtype=torch.float32, device=next(self.parameters()).device)
        return self.net(x)

if __name__ == "__main__":
    model = YahtzeeRL().to(device)
    env = YahtzeeEnv()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    sum_scores = 0

    # Table to keep track of average return at each point in game (turn, rolls_remaining):
    baseline = torch.zeros((13, rolls_per_turn + 1))
    seen = torch.zeros_like(baseline, dtype=bool)
    baseline_lr = 0.01

    for iter in range(max_iters):
        batch_loss = 0
        batch_keys = []
        batch_returns = []
        for _ in range(batch_size):
            obs = env.reset()
            rewards = []
            log_probs = []
            keys = [] # Keeps track of (turn, rolls_remaining) pairs we've seen
            while not env.game.game_over:
                turn = sum(v is not None for v in env.game.board.values())
                keys.append((turn, env.game.rolls_remaining))
                logits = model(obs)
                # Use a mask to prevent illegal moves:
                mask = torch.from_numpy(env.valid_actions() == 0).to(logits.device)
                logits.masked_fill_(mask, float("-inf")) # masks in-place
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                log_probs.append(dist.log_prob(action))
                obs, reward = env.step(action.item())
                rewards.append(reward)

            # Calculate return at each step:
            returns = []
            G = 0
            for r in reversed(rewards):
                G = r + gamma * G
                returns.append(G)
            returns.reverse()
            returns = torch.tensor(returns, dtype=torch.float32)
            b = torch.tensor([baseline[k] for k in keys], dtype=torch.float32)
            advantages = (returns - b).to(device)

            batch_loss += -(advantages * torch.stack(log_probs)).sum()
            batch_keys.extend(keys)
            batch_returns.extend(returns.tolist())

            sum_scores += sum(rewards)

        optimizer.zero_grad()
        (batch_loss / batch_size).backward()
        optimizer.step()

        for k, G in zip(batch_keys, batch_returns):
            if not seen[k]:
                baseline[k] = G
                seen[k] = True
            else:
                baseline[k] += baseline_lr * (G - baseline[k])

        if iter % (max_iters // 20) == 0 and iter != 0:
            print(f"iter {iter}, avg score {round(sum_scores / ((max_iters // 20) * batch_size), 1)}")
            sum_scores = 0

    torch.save(model.state_dict(), "model.pt")
