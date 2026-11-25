""" Train a RL model to learn Yahtzee """

"""
TODO:
- Think about what it could mean to include the potential scores as part of the observation
- Try actor-critic and PPO
- Anneal beta so that entropy is rewarded/penalized differently as the training progresses
- Vectorize whole environment
"""

import json
import os
import uuid

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from game import YahtzeeEnv
from game import rolls_per_turn

torch.manual_seed(42)

gamma = 1.0 # 0-1. Lower number (e.g., 0.99) favors present rewards over future
beta = 0.03 # entropy bonus weight (higher = more exploration). 
n_obs = 22
n_moves = 45
max_iters = 100
n_logs = max_iters // 20
batch_size = 128
lr = 3e-3
MODELS_DIR = "models"
device = "cuda" if torch.cuda.is_available() else "cpu"

class YahtzeeRL(nn.Module):

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden), # change input shape?
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )
        self.policy_head = nn.Linear(hidden, n_moves) # Actor
        self.value_head = nn.Linear(hidden, 1) # Critic


    def forward(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=next(self.parameters()).device)
        h = self.net(x) # Hidden layers
        logits = self.policy_head(h)
        value = self.value_head(h).squeeze(-1)
        return logits, value


@torch.no_grad()
def evaluate_greedy(model, n_games=256):
    envs = [YahtzeeEnv() for _ in range(n_games)]
    obs = np.stack([env.reset() for env in envs])
    total = 0.0
    while True:
        active = [i for i, env in enumerate(envs) if not env.game.game_over]
        if not active:
            break
        logits = model(obs[active])[0]
        mask = torch.from_numpy(np.stack([envs[i].valid_actions() == 0 for i in active])).to(device)
        logits.masked_fill_(mask, float("-inf"))
        actions = logits.argmax(dim=-1)
        for j, i in enumerate(active):
            o, r = envs[i].step(actions[j].item())
            obs[i] = o
            total += r
    return total / n_games


def save_model(state_dict, eval_score, notes=""):
    """Save weights to models/model_{score}_{random}.pt and record hyperparameters in models/hyperparameters.json"""
    os.makedirs(MODELS_DIR, exist_ok=True)
    filename = f"model_{eval_score:.0f}_{uuid.uuid4().hex[:8]}.pt"
    torch.save(state_dict, os.path.join(MODELS_DIR, filename))

    index_path = os.path.join(MODELS_DIR, "hyperparameters.json")
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
    index[filename] = {
        "max_iters": max_iters,
        "batch_size": batch_size,
        "gamma": gamma,
        "beta": beta,
        "lr": lr,
        "notes": notes,
    }
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    print(f"saved {filename}")


def play_game_batch(envs, model):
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
            logits = model(obs[active])[0]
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
    return batch_rewards, batch_keys, obs_hist, action_hist, mask_hist


def main():
    model = YahtzeeRL().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    envs = [YahtzeeEnv() for _ in range(batch_size)]
    sum_scores = 0
    sum_entropy = 0
    last_eval = None

    # Table to keep track of average return at each point in game (turn, rolls_remaining):
    baseline = torch.zeros((13, rolls_per_turn + 1))
    baseline_lr = 0.01
    seen = torch.zeros_like(baseline, dtype=bool)

    for iter in range(1, max_iters+1):
        # Play batch of games:
        batch_rewards, batch_keys, obs_hist, action_hist, mask_hist = play_game_batch(envs, model)
        # Compute returns:
        batch_returns = [[] for _ in range(batch_size)]
        batch_advantages = [[] for _ in range(batch_size)]
        for i, rewards in enumerate(batch_rewards):
            G = 0
            for r in reversed(rewards):
                G = r + gamma * G
                batch_returns[i].append(G)
                sum_scores += r
            batch_returns[i].reverse()
            batch_returns[i] = torch.tensor(batch_returns[i], dtype=torch.float32)
            b = torch.tensor([baseline[k] for k in batch_keys[i]], dtype=torch.float32)
            batch_advantages[i] = (batch_returns[i] - b).to(device)

        # Convert everything into one long series:
        obs_t = torch.from_numpy(np.stack([o for game in obs_hist for o in game])).to(device) # (n_total_steps, n_obs)
        actions_t = torch.tensor([a for game in action_hist for a in game], device=device) # (n_total_steps, ) - total steps across all games
        mask_t = torch.stack([m for game in mask_hist for m in game])
        advantages_t = torch.cat(batch_advantages)
        # z-score scaling:
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        # Learn:
        logits = model(obs_t)[0]
        logits = logits.masked_fill(mask_t, float("-inf"))
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions_t)
        pg_loss = -(advantages_t * log_probs).sum() / batch_size
        entropy = dist.entropy()
        sum_entropy += entropy.mean().item()
        ent_loss = -beta * entropy.sum() / batch_size # Reward if there's higher entropy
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

        if iter % n_logs == 0:
            greedy = evaluate_greedy(model)
            last_eval = greedy
            print(f"iter {iter}, avg score {round(sum_scores / (n_logs * batch_size), 1)}, greedy {greedy:.1f}, entropy {sum_entropy / n_logs:.3f}")
            sum_entropy = 0 # e^(entropy score) ~= number of moves the model is exploring
            sum_scores = 0

    if last_eval is None:  # no eval ran (very small max_iters)
        last_eval = evaluate_greedy(model)

    save_model(model.state_dict(), last_eval)

    return


if __name__ == "__main__":
    main()
