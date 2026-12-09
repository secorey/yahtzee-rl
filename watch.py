""" Watch a trained model play a single game of Yahtzee """

import torch
import torch.nn as nn

from game import YahtzeeEnv, board

n_obs = 22
n_moves = 45


# Duplicated from train.py so importing doesn't kick off training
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
        x = torch.tensor(obs, dtype=torch.float32)
        return self.net(x)


def describe(action, dice):
    if action <= 31:
        held = [dice[i] for i in range(5) if action & (1 << i)]
        return f"Re-roll, holding {held}"
    return f"Score {board[action - 32]}"


model = YahtzeeRL()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

env = YahtzeeEnv()
obs = env.reset()

while not env.game.game_over:
    print(f"\n{env.game}")
    input("\nPress enter to see the model's move...")
    with torch.no_grad():
        logits = model(obs)
    logits[torch.from_numpy(env.valid_actions() == 0)] = float("-inf")
    action = logits.argmax().item()
    print(describe(action, env.game.dice))
    obs, reward = env.step(action)
    if reward:
        print(f"+{reward} points")

print(f"\n{env.game}")
print(f"\nFinal score: {env.game.final_score()}")

