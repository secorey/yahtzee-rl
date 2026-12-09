""" Play Yahtzee in the terminal on VecYahtzeeEnv, or watch a model trained by train.py play

Usage:
    python play_vectorized.py                              # play yourself
    python play_vectorized.py --model models/model_X.pt    # watch the model play
    python play_vectorized.py --model models/model_X.pt --human   # play yourself, with model hints
"""

import argparse

import numpy as np
import torch

from game_vectorized import ALL_ROLLS, KEEPS, N_POS, OBS_DIM, POS_TO_KEEP, POS_VALID, SCORE_TABLE, VecYahtzeeEnv
from train import YahtzeeRL

CATEGORIES = [
    "Ones", "Twos", "Threes", "Fours", "Fives", "Sixes",
    "Three of a kind", "Four of a kind", "Full house",
    "Small straight", "Large straight", "Yahtzee", "Chance",
]

KEEP_LOOKUP = {tuple(int(x) for x in k): i for i, k in enumerate(KEEPS)}


def dice_from_counts(counts):
    """ Converts a value-count vector (6,) into a sorted list of die faces """
    return [face + 1 for face in range(6) for _ in range(int(counts[face]))]


def load_model(path):
    """ Loads a state dict saved by train.py, inferring the hidden width and input size from the weights """
    state_dict = torch.load(path, map_location="cpu")
    hidden, in_dim = state_dict["net.0.weight"].shape
    model = YahtzeeRL(hidden=hidden, in_dim=in_dim)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def model_action(model, env, obs):
    """ Greedy action (same as evaluate_greedy in train.py) """
    logits, _ = model(obs)
    logits[torch.from_numpy(env.valid_actions() == 0)] = float("-inf")
    return int(logits[0].argmax())


def describe(action, roll_index):
    if action < N_POS:
        held = dice_from_counts(KEEPS[POS_TO_KEEP[roll_index, action]])
        return f"Re-roll, holding {held}" if held else "Re-roll all dice"
    return f"Score {CATEGORIES[action - N_POS]}"


def print_board(game, total):
    print("\n" + "-" * 44)
    for i, name in enumerate(CATEGORIES):
        val = game.board[0, i]
        if np.isnan(val):
            preview = int(SCORE_TABLE[game.roll_index[0], i])
            shown = f"   (would score {preview})"
        else:
            shown = f"{int(val):>4}"
        print(f"  {i + 1:>2}. {name:<16}{shown}")
        if i == 5:
            bonus = "achieved" if game.upper_bonus_achieved[0] else "not yet"
            print(f"      Upper total: {game.upper_total[0]}/63  (bonus {bonus})")
    print(f"  Total score: {total}")
    print("-" * 44)


def parse_keep(text, roll_index):
    """ Parses dice faces like '556' into a positional keep action (0-31), or returns None """
    text = text.replace(" ", "").replace(",", "")
    if not all(c in "123456" for c in text):
        return None
    counts = np.bincount([int(c) - 1 for c in text], minlength=6)
    keep = KEEP_LOOKUP.get(tuple(int(x) for x in counts))
    if keep is None:
        return None
    matches = np.flatnonzero(POS_VALID[roll_index] & (POS_TO_KEEP[roll_index] == keep))
    return int(matches[0]) if len(matches) else None


def human_action(env):
    """ Prompts until the user enters a legal action; returns it as an env action index """
    game = env.game
    valid = env.valid_actions()[0]
    while True:
        prompt = ("Enter 'r <faces to keep>' to reroll (e.g. 'r 556', or 'r' to reroll all),\n"
                  "or 's <category #>' to score: ")
        cmd = input(prompt).strip().lower()

        if cmd.startswith("r"):
            if game.rolls_remaining == 0:
                print("No rolls remaining - you must score.")
                continue
            action = parse_keep(cmd[1:], game.roll_index[0])
            if action is None:
                print("Invalid keep: faces must be a subset of the current dice.")
                continue
            return action
        if cmd.startswith("s"):
            try:
                cat = int(cmd[1:]) - 1
            except ValueError:
                print("Enter a category number, e.g. 's 12'.")
                continue
            if not 0 <= cat < 13:
                print("Category must be between 1 and 13.")
                continue
            if not valid[N_POS + cat]:
                print(f"{CATEGORIES[cat]} is already filled.")
                continue
            return N_POS + cat
        print("Unrecognized command.")


def main():
    parser = argparse.ArgumentParser(description="Play Yahtzee, or watch a trained model play")
    parser.add_argument("--model", help="path to a model saved by train.py, e.g. models/model_221_877682d8.pt")
    parser.add_argument("--human", action="store_true",
                        help="with --model: you play, and the model's suggested move is shown as a hint")
    parser.add_argument("--no-pause", action="store_true", help="when watching, don't wait for enter between moves")
    args = parser.parse_args()

    model = load_model(args.model) if args.model else None
    model_plays = model is not None and not args.human

    # Older models were trained without the potential-score features
    env = VecYahtzeeEnv(n=1, potential_scores=model is None or model.net[0].in_features == OBS_DIM)
    obs = env.reset()
    game = env.game
    total = 0
    last_turn = -1

    while not game.game_over[0]:
        if game.turn[0] != last_turn:
            last_turn = game.turn[0]
            print_board(game, total)
            print(f"\nTurn {game.turn[0] + 1}/13")

        roll_index = game.roll_index[0]
        print(f"Dice: {dice_from_counts(ALL_ROLLS[roll_index])}   (rolls remaining: {game.rolls_remaining})")

        suggestion = model_action(model, env, obs) if model is not None else None
        if model_plays:
            action = suggestion
            print(f"Model: {describe(action, roll_index)}")
            if not args.no_pause:
                input("Press enter for the next move...")
        else:
            if suggestion is not None:
                print(f"(Model hint: {describe(suggestion, roll_index)})")
            action = human_action(env)

        obs, reward, _, _ = env.step(np.array([action]))
        if action >= N_POS:
            points = int(reward[0])
            total += points
            print(f"\n>>> Scored {points} points in {CATEGORIES[action - N_POS]}")

    print_board(game, total)
    print(f"\nGame over! Final score: {total}")


if __name__ == "__main__":
    main()
