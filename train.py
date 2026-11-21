""" Train a RL model to learn Yahtzee """

"""
TODO:
- Think about what it could mean to include the potential scores as part of the observation
- Parallelize to run multiple games at once, averaging gradients over games
- Log the average policy entropy to see if the agent keeps exploring or swings around too much
- Try actor-critic and PPO
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from game import YahtzeeEnv
from game import rolls_per_turn

torch.manual_seed(42)

gamma = 0.99 # 0-1. Lower number (e.g., 0.99) favors present rewards over future
beta = 0.5 # entropy bonus weight (higher = more exploration)
n_obs = 22
n_moves = 45
max_iters = 50000
batch_size = 16
lr = 2e-3
device = "cuda" if torch.cuda.is_available() else "cpu"

class YahtzeeRL(nn.Module):

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden), # change input shape?
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_moves)
        )


    def forward(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=next(self.parameters()).device)
        return self.net(x)


def main():
    model = YahtzeeRL().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    envs = [YahtzeeEnv() for _ in range(batch_size)]
    sum_scores = 0
    sum_entropy = 0

    # Table to keep track of average return at each point in game (turn, rolls_remaining):
    baseline = torch.zeros((13, rolls_per_turn + 1))
    baseline_lr = 0.01
    seen = torch.zeros_like(baseline, dtype=bool)

    for iter in range(max_iters):
        obs = np.stack([env.reset() for env in envs]) # (batch_size, n_obs)

        batch_rewards = [[] for _ in range(batch_size)]
        obs_hist = [[] for _ in range(batch_size)]
        action_hist = [[] for _ in range(batch_size)]
        mask_hist = [[] for _ in range(batch_size)]
        batch_keys = [[] for _ in range(batch_size)]
        while True:
            active = [i for i, env in enumerate(envs) if not env.game.game_over]
            if not active:
                break
            for i in active:
                batch_keys[i].append((envs[i].game.turn, envs[i].game.rolls_remaining))
            with torch.no_grad():
                logits = model(obs[active])
                mask = torch.from_numpy(np.stack([envs[i].valid_actions() == 0 for i in active])).to(device) # (n_active_games, n_moves)
                logits.masked_fill_(mask, float("-inf"))
                actions = Categorical(logits=logits).sample()
            for j, i in enumerate(active):
                obs_hist[i].append(obs[i].copy())
                action_hist[i].append(actions[j].item())
                mask_hist[i].append(mask[j])
                o, r = envs[i].step(actions[j].item())
                obs[i] = o
                batch_rewards[i].append(r)
                sum_scores += r

        # Compute returns:
        batch_returns = [[] for _ in range(batch_size)]
        batch_advantages = [[] for _ in range(batch_size)]
        for i, rewards in enumerate(batch_rewards):
            G = 0
            for r in reversed(rewards):
                G = r + gamma * G
                batch_returns[i].append(G)
            batch_returns[i].reverse()
            batch_returns[i] = torch.tensor(batch_returns[i], dtype=torch.float32)
            b = torch.tensor([baseline[k] for k in batch_keys[i]], dtype=torch.float32)
            batch_advantages[i] = (batch_returns[i] - b).to(device)

        # Convert everything into one long series:
        obs_t = torch.from_numpy(np.stack([o for game in obs_hist for o in game])).to(device) # (n_total_steps, n_obs)
        actions_t = torch.tensor([a for game in action_hist for a in game], device=device) # (n_total_steps, ) - total steps across all games
        mask_t = torch.stack([m for game in mask_hist for m in game])
        advantages_t = torch.cat(batch_advantages)

        # Learn:
        logits = model(obs_t)
        logits = logits.masked_fill(mask_t, float("-inf"))
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions_t)
        pg_loss = -(advantages_t * log_probs).sum() / batch_size
        entropy = dist.entropy()
        sum_entropy += entropy.mean().item()
        ent_loss = -beta * entropy.sum() / batch_size
        loss = pg_loss + ent_loss
        

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update baselines:
        for keys, returns in zip(batch_keys, batch_returns):
            for k, G in zip(keys, returns):
                if not seen[k]:
                    baseline[k] = G
                    seen[k] = True
                else:
                    baseline[k] += baseline_lr * (G - baseline[k])

        if iter % (max_iters // 20) == 0 and iter != 0:
            n = max_iters // 20
            print(f"iter {iter}, avg score {round(sum_scores / (n * batch_size), 1)}, entropy {sum_entropy / n:.3f}")
            sum_entropy = 0
            sum_scores = 0

    torch.save(model.state_dict(), "model.pt")

    return


if __name__ == "__main__":
    main()
