""" Train a RL model to learn Yahtzee """

import argparse
import fcntl
import json
import os
import time
import uuid

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from game_vectorized_2 import VecYahtzeeEnv
from game_vectorized_2 import ROLLS_PER_TURN, OBS_DIM, N_ACTIONS

torch.set_num_threads(1)

gamma = 1.0 # 0-1. Lower number (e.g., 0.99) favors present rewards over future
beta = 0.15 # starting entropy bonus weight (higher = more exploration)
beta_end = 0.01 # entropy bonus weight at the end of training (linearly annealed from beta)
lam = 0.90 # lambda for GAE
clip_eps = 0.2 # PPO clip range for the policy ratio
ppo_epochs = 4 # passes over each rollout
n_minibatches = 8 # minibatches per pass
obs_dim = OBS_DIM # 22 base features + 13 potential category scores
moves_dim = N_ACTIONS # 462 keeps + 13 scoring categories = 475
max_iters = 5000
seed = 42 # seeds torch and the training/eval environments
n_logs = max_iters // 20
batch_size = 1024
lr = 1e-3 # starting learning rate
lr_end = 1e-4 # final learning rate (linearly annealed from lr). None = constant lr
reward_scaling_factor = 50
max_actions = 13 * (ROLLS_PER_TURN)
MODELS_DIR = "models"
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.mps.is_available() else "cpu")
hidden_dim = 256

class YahtzeeRL(nn.Module):

    def __init__(self, hidden=hidden_dim, in_dim=obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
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
def evaluate_greedy(model, n_games=512):
    # Separate seed from training so eval doesn't replay the training dice. Every eval plays the same games,
    # so changes in the greedy score across iterations come from the model rather than dice luck
    env = VecYahtzeeEnv(n=n_games, seed=seed + 1)
    obs = env.reset() # (n_games, obs_dim)
    active = np.ones(n_games, dtype=np.bool_)
    over = False
    total = 0.0
    while not over:
        logits, _ = model(obs)
        mask_np = ~env.valid_actions().astype(np.bool_) # (n_games, moves_dim)
        mask_np[~active, 0] = False # dummy action for inactive games (ignored by env.step)
        logits.masked_fill_(torch.from_numpy(mask_np).to(device), float("-inf"))
        actions = logits.argmax(dim=-1).cpu().numpy()
        obs, r, active, over = env.step(actions)
        total += r.sum()
    return total / n_games


def save_model(state_dict, eval_score, avg_score, train_time, notes=""):
    """Save weights to models/model_{score}_{random}.pt and record hyperparameters in models/hyperparameters.json"""
    os.makedirs(MODELS_DIR, exist_ok=True)
    filename = f"model_{eval_score:.0f}_{uuid.uuid4().hex[:8]}.pt"
    torch.save(state_dict, os.path.join(MODELS_DIR, filename))

    index_path = os.path.join(MODELS_DIR, "hyperparameters.json")
    # Lock so concurrent sweep runs don't clobber each other's read-modify-write of the index
    lock_file = open(index_path + ".lock", "w")
    fcntl.flock(lock_file, fcntl.LOCK_EX)
    index = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
    index[filename] = {
        "max_iters": max_iters,
        "batch_size": batch_size,
        "gamma": gamma,
        "beta": beta,
        "beta_end": beta_end,
        "lam": lam,
        "clip_eps": clip_eps,
        "ppo_epochs": ppo_epochs,
        "n_minibatches": n_minibatches,
        "lr": lr,
        "lr_end": lr if lr_end is None else lr_end,
        "hidden_dim": hidden_dim,
        "obs_dim": obs_dim,
        "seed": seed,
        "greedy_score": round(float(eval_score), 2),
        "avg_score": round(float(avg_score), 2),
        "train_time_sec": round(train_time, 1),
        "notes": notes,
    }
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    fcntl.flock(lock_file, fcntl.LOCK_UN)
    lock_file.close()
    print(f"saved {filename}")


def gumbel_max_sample(logits):
    """
    Sample one action per row from softmax(logits) via the Gumbel-max trick
    """
    return (logits - torch.empty_like(logits).exponential_().log()).argmax(dim=-1)


def play_game_batch(env, model):
    obs = env.reset() # (n, obs_dim)
    n = env.n # Should be equivalent to batch size

    obs_buf = np.zeros((n, max_actions, obs_dim), np.float32)
    action_buf = np.zeros((n, max_actions), np.int32)
    mask_buf = np.zeros((n, max_actions, moves_dim), np.bool_)
    reward_buf = np.zeros((n, max_actions), np.float32)
    active_buf = np.zeros((n, max_actions), np.bool_)

    over = False
    i = 0
    active = np.ones(n, dtype=np.bool_)

    while not over:
        active_buf[:, i] = active
        with torch.no_grad():
            logits, _ = model(obs)
            mask_np = ~env.valid_actions().astype(np.bool_) # (n, moves_dim)
            # Inactive games (waiting / finished) may have no legal actions; leave a dummy
            # action open so the row isn't all -inf (-> NaN). env.step ignores these actions.
            mask_np[~active, 0] = False
            mask = torch.from_numpy(mask_np).to(device)
            logits.masked_fill_(mask, float("-inf")) # Fill invalid actions with -inf logit
            actions = gumbel_max_sample(logits)
        actions_np = actions.cpu().numpy()
        obs_buf[:, i, :] = obs
        action_buf[:, i] = actions_np
        mask_buf[:, i, :] = mask_np
        obs, r, active, over = env.step(actions_np)
        reward_buf[:, i] = r
        i += 1

    return reward_buf, obs_buf, action_buf, mask_buf, active_buf


def ppo_update(model, optimizer, obs_t, actions_t, mask_t, old_log_probs, adv_t, returns_t, beta_now):
    """
    Run several epochs of clipped-objective minibatch updates on one rollout
    """
    n_steps = obs_t.shape[0]
    mb_size = max(1, n_steps // n_minibatches)
    total_entropy, total_kl, total_clipfrac, n_updates = 0.0, 0.0, 0.0, 0

    for _ in range(ppo_epochs):
        # Take random minibatches of the data
        perm = torch.randperm(n_steps, device=device)
        for start in range(0, n_steps, mb_size):
            idx = perm[start:start + mb_size]

            logits, values = model(obs_t[idx])
            logits = logits.masked_fill(mask_t[idx], float("-inf"))
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(actions_t[idx])

            # Clipped surrogate objective:
            log_ratio = log_probs - old_log_probs[idx]
            ratio = log_ratio.exp()
            adv = adv_t[idx]
            surr1 = ratio * adv
            surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = (returns_t[idx] - values).pow(2).mean()
            entropy = dist.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - beta_now * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                total_entropy += entropy.item()
                total_kl += ((ratio - 1) - log_ratio).mean().item() # approx KL(old || new)
                total_clipfrac += ((ratio - 1).abs() > clip_eps).float().mean().item()
            n_updates += 1

    return total_entropy / n_updates, total_kl / n_updates, total_clipfrac / n_updates


def parse_args():
    parser = argparse.ArgumentParser(description="Train an actor-critic model to play Yahtzee")
    parser.add_argument("--max-iters", type=int, default=max_iters, help="number of training iterations")
    parser.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True,
                        help="save the final model to models/ (use --no-save-model to skip)")
    parser.add_argument("--batch-size", type=int, default=batch_size, help="games played per iteration")
    parser.add_argument("--lr", type=float, default=lr, help="starting learning rate")
    parser.add_argument("--lr-end", type=float, default=lr_end,
                        help="final learning rate, linearly decayed from --lr (default: no decay)")
    parser.add_argument("--hidden-dim", type=int, default=hidden_dim, help="hidden layer width")
    parser.add_argument("--gamma", type=float, default=gamma, help="discount factor (0-1)")
    parser.add_argument("--beta", type=float, default=beta, help="starting entropy bonus weight")
    parser.add_argument("--beta-end", type=float, default=beta_end, help="final entropy bonus weight (linear anneal)")
    parser.add_argument("--lam", type=float, default=lam, help="lambda for GAE")
    parser.add_argument("--clip-eps", type=float, default=clip_eps, help="PPO clip range")
    parser.add_argument("--ppo-epochs", type=int, default=ppo_epochs, help="PPO epochs per rollout")
    parser.add_argument("--n-minibatches", type=int, default=n_minibatches, help="PPO minibatches per epoch")
    parser.add_argument("--seed", type=int, default=seed, help="random seed for torch and the game environments")
    return parser.parse_args()


def main(save=True):
    torch.manual_seed(seed)
    model = YahtzeeRL(hidden=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    env = VecYahtzeeEnv(n=batch_size, seed=seed)
    sum_entropy = 0
    sum_kl = 0
    sum_clipfrac = 0
    last_eval = None
    start_time = time.perf_counter()

    for i in range(1, max_iters+1):
        # Play batch of games:
        reward_buf, obs_buf, action_buf, mask_buf, active_buf = play_game_batch(env, model)
        
        # Keep only the steps where each game actually made a decision:
        valid = active_buf # (batch_size, max_actions)
        obs_t = torch.from_numpy(obs_buf[valid]).to(device) # masks and reshapes reshapes (batch_size, max_actions, obs_dim) -> (n_total_steps, obs_dim)
        actions_t = torch.from_numpy(action_buf[valid]).long().to(device) # (batch_size, max_actions) -> (n_total_steps,)
        mask_t = torch.from_numpy(mask_buf[valid]).bool().to(device) # (batch_size, max_actions, moves_dim) -> (n_total_steps, moves_dim)
        rewards_t = torch.from_numpy(reward_buf[valid]).to(device) # (n_total_steps,)

        # Mark the final step of each game (no next state -> bootstrap value of 0):
        last_step = max_actions - 1 - np.argmax(valid[:, ::-1], axis=1) # index of each game's last active step. (batch_size,)
        dones = np.zeros_like(valid)
        dones[np.arange(batch_size), last_step] = True # (batch_size, max_actions). True represents the index at which the last step was made
        not_done_t = torch.from_numpy(~dones[valid]).float().to(device) # (n_total_steps,)

        with torch.no_grad():
            # Log-probs and values under the policy that played the games (model hasn't changed since the rollout):
            old_logits, values = model(obs_t)
            old_logits = old_logits.masked_fill(mask_t, float("-inf")) # (n_total_steps, moves_dim)
            old_log_probs = Categorical(logits=old_logits).log_prob(actions_t) # (n_total_steps,)

            # compute TD:
            next_values = torch.cat([values[1:], values.new_zeros(1)]) # V(s_{t+1}) in the flattened series
            td_target = (rewards_t / reward_scaling_factor) + gamma * next_values * not_done_t # zero out across game boundaries
            td_error_t = td_target - values # TD error

            # compute GAE:
            # Compute (γλ) ** i
            positions = np.arange(0, not_done_t.size()[0])
            last_zero = np.maximum.accumulate(np.where(not_done_t.cpu() == 0, positions, 0))
            exp = (gamma * lam) ** (positions - np.r_[0, last_zero][:-1])
            # GAE[t] = TD_error[t] + (gamma*lam) * TD_error[t+1] + (gamma*lam)**2 * TD_error[t+2] + ...
            next_zero = np.minimum.accumulate(np.where(not_done_t.cpu() == 0, positions, positions[-1])[::-1])[::-1] # index of each game's last step
            rev_cumulative = np.cumsum(np.flip(td_error_t.detach().cpu().numpy() * exp))
            prefix = np.concatenate((np.zeros(1, dtype=rev_cumulative.dtype), rev_cumulative))
            GAE = (np.flip(rev_cumulative) - prefix[positions[-1] - next_zero]) / exp

            gae_t = torch.from_numpy(GAE).float().to(device) # (n_total_steps,)
            returns_t = gae_t + values # critic target (lambda-return)
            # Normalize advantages:
            adv_t = (gae_t - gae_t.mean()) / (gae_t.std() + 1e-8)

        # Linearly anneal the entropy bonus from beta -> beta_end over training:
        frac = (i - 1) / max(1, max_iters - 1)
        beta_now = beta + frac * (beta_end - beta)

        # Linearly decay the learning rate from lr -> lr_end over training:
        if lr_end is not None:
            for group in optimizer.param_groups:
                group["lr"] = lr + frac * (lr_end - lr)

        entropy, kl, clipfrac = ppo_update(model, optimizer, obs_t, actions_t, mask_t,
                                           old_log_probs, adv_t, returns_t, beta_now)
        sum_entropy += entropy
        sum_kl += kl
        sum_clipfrac += clipfrac

        if i % n_logs == 0:
            greedy = evaluate_greedy(model)
            last_eval = greedy
            print(f"iter {i}, avg score {round((rewards_t.sum() /  batch_size).item(), 1)}, greedy {greedy:.1f}, "
                  f"entropy {sum_entropy / n_logs:.3f}, "
                  f"kl {sum_kl / n_logs:.4f}, clipfrac {sum_clipfrac / n_logs:.3f}")
            sum_entropy = 0 # e^(entropy score) ~= number of moves the model is exploring
            sum_kl = 0
            sum_clipfrac = 0

    # Calculate final greedy score on larger run:
    final_greedy = evaluate_greedy(model, n_games=10000)

    last_avg = (rewards_t.sum() / batch_size).item() # avg (sampled, non-greedy) score of the final rollout
    train_time = time.perf_counter() - start_time

    if save:
        save_model(model.state_dict(), final_greedy, last_avg, train_time)
    else:
        print(f"final greedy {final_greedy:.1f}")

    return


if __name__ == "__main__":
    args = parse_args()
    # Override the module-level hyperparameters (read as globals throughout this file)
    max_iters = args.max_iters
    batch_size = args.batch_size
    lr = args.lr
    lr_end = args.lr_end
    hidden_dim = args.hidden_dim
    gamma = args.gamma
    beta = args.beta
    beta_end = args.beta_end
    lam = args.lam
    clip_eps = args.clip_eps
    ppo_epochs = args.ppo_epochs
    n_minibatches = args.n_minibatches
    seed = args.seed
    n_logs = max(1, max_iters // 20)
    main(save=args.save_model)
