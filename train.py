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
obs_dim = 22
moves_dim = 45
max_iters = 20000
n_logs = max_iters // 20
batch_size = 128
lr = 3e-3
reward_scaling_factor = 50
max_actions = 13 * (rolls_per_turn + 1)
MODELS_DIR = "models"
device = "cuda" if torch.cuda.is_available() else "cpu"

class YahtzeeRL(nn.Module):

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), # change input shape?
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )
        self.policy_head = nn.Linear(hidden, moves_dim) # Actor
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
        logits, _ = model(obs[active])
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
    obs = np.stack([env.reset() for env in envs]) # (batch_size, obs_dim)

    obs_buf = np.zeros((batch_size, max_actions, obs_dim), np.float32)
    action_buf = np.zeros((batch_size, max_actions), np.int32)
    mask_buf = np.zeros((batch_size, max_actions, moves_dim), np.bool_)
    reward_buf = np.zeros((batch_size, max_actions), np.float32)
    lengths = np.zeros(batch_size, np.uint8) # record the length of each game

    while True:
        active = [i for i, env in enumerate(envs) if not env.game.game_over]
        if not active:
            break
        with torch.no_grad():
            logits, _ = model(obs[active])
            mask = torch.from_numpy(np.stack([envs[i].valid_actions() == 0 for i in active])).to(device) # (n_active_games, moves_dim)
            logits.masked_fill_(mask, float("-inf"))
            actions = Categorical(logits=logits).sample()
        actions_np = actions.cpu().numpy()
        mask_np = mask.cpu().numpy()
        for j, i in enumerate(active):
            t = lengths[i] # current turn of the game (0 = first turn)
            obs_buf[i, t] = obs[i]
            action_buf[i, t] = actions_np[j]
            mask_buf[i, t] = mask_np[j]
            o, r = envs[i].step(actions[j].item())
            obs[i] = o
            reward_buf[i, t] = r
            lengths[i] += 1

    return reward_buf, obs_buf, action_buf, mask_buf, lengths


def main():
    model = YahtzeeRL().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    envs = [YahtzeeEnv() for _ in range(batch_size)]
    sum_entropy = 0
    last_eval = None

    # Table to keep track of average return at each point in game (turn, rolls_remaining):
    baseline = torch.zeros((13, rolls_per_turn + 1))
    baseline_lr = 0.01
    seen = torch.zeros_like(baseline, dtype=bool)

    for iter in range(1, max_iters+1):
        # Play batch of games:
        reward_buf, obs_buf, action_buf, mask_buf, lengths = play_game_batch(envs, model)
        
        # Mask the invalid actions:
        valid = np.arange(max_actions)[None, :] < lengths[:, None]
        obs_t = torch.from_numpy(obs_buf[valid]).to(device) # masks and reshapes reshapes (batch_size, max_actions, obs_dim) -> (n_total_steps, obs_dim)
        # actions_t = torch.tensor([a for game in action_hist for a in game], device=device) # (n_total_steps, ) - total steps across all games
        actions_t = torch.from_numpy(action_buf[valid]).long().to(device) # (batch_size, max_actions) -> (n_total_steps, )
        # mask_t = torch.stack([m for game in mask_hist for m in game])
        mask_t = torch.from_numpy(mask_buf[valid]).bool().to(device) # (batch_size, max_actions, moves_dim) -> (n_total_steps, moves_dim)
        rewards_t = torch.from_numpy(reward_buf[valid]).to(device) # (n_total_steps, )

        # Run the network on all states for this batch:
        logits, values = model(obs_t)
        logits = logits.masked_fill(mask_t, float("-inf")) # (n_total_steps, moves_dim)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions_t) # (n_total_steps, )
        # Mark the final step of each game (no next state -> bootstrap value of 0):
        steps = np.arange(max_actions)[None, :]
        dones = steps == (lengths.astype(np.int64)[:, None] - 1) # (batch_size, max_actions)
        not_done_t = torch.from_numpy(~dones[valid]).float().to(device) # (n_total_steps, )
        # compute TD:
        with torch.no_grad():
            next_values = torch.cat([values[1:], values.new_zeros(1)]) # V(s_{t+1}) in the flattened series
            td_target = (rewards_t / reward_scaling_factor) + gamma * next_values * not_done_t # zero out across game boundaries
        advantages_t = td_target - values
        # Compute loss:
        actor_loss = -(log_probs * advantages_t.detach()).mean()
        critic_loss = advantages_t.pow(2).mean()
        entropy = dist.entropy()
        loss = actor_loss + 0.5 * critic_loss - beta * entropy.mean()
        sum_entropy += entropy.mean().item()

        # backprop:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5) # not sure what this does
        optimizer.step()

        if iter % n_logs == 0:
            greedy = evaluate_greedy(model)
            last_eval = greedy
            print(f"iter {iter}, avg score {round((rewards_t.sum() /  batch_size).item(), 1)}, greedy {greedy:.1f}, entropy {sum_entropy / n_logs:.3f}")
            sum_entropy = 0 # e^(entropy score) ~= number of moves the model is exploring

    if last_eval is None:  # no eval ran (very small max_iters)
        last_eval = evaluate_greedy(model)

    save_model(model.state_dict(), last_eval)

    return


if __name__ == "__main__":
    main()
