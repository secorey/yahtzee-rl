"""
TODO:
- Define ground truth for rules (i.e., the source of where we get the rules from)
"""

from collections import Counter
import random

import numpy as np

# random.seed(42)
# np.random.seed(42)

n_dice = 5
board = ["ones", "twos", "threes", "fours", "fives", "sixes", "toak", "foak",
         "fh", "ss", "ls", "yahtzee", "chance"]
upper_val_map = {
    "ones": 1,
    "twos": 2,
    "threes": 3,
    "fours": 4,
    "fives": 5,
    "sixes": 6
}
upper_bonus_threshold = 63
upper_bonus_score = 35
yahtzee_bonus_score = 50
rolls_per_turn = 2


class GameCompleteError(Exception):
    """Raised when an action requires an unfilled category but the board is full."""


class GameState:
    def __init__(self):
        self.board = {cat: None for cat in board}
        self.game_over = False
        self.upper_total = 0
        self.upper_bonus_threshold = upper_bonus_threshold
        self.upper_bonus_score = upper_bonus_score
        self.upper_bonus_achieved = False
        self.turn = 0 # number of completed turns
        self._new_turn() # initialize self.dice and self.rolls_remaining

    def __repr__(self):
        board_repr = "\n".join([f"{key}: {val}" for key, val in self.board.items()])
        string = board_repr + f"\n{self.dice}"
        string += f"\nRolls remaining: {self.rolls_remaining}"
        return string

    def roll(self, held=None):
        """ held is a tuple of held numbers """
        if held is None:
            held = tuple()
        elif isinstance(held, int):
            held = (held,)
        else:
            held = tuple(held)
        if not Counter(held) <= Counter(self.dice):
            raise Exception("Held dice must be a subset of current dice")
        if self.rolls_remaining == 0:
            raise Exception("No rolls remaining")
        k = n_dice - len(held)
        self.dice = tuple(sorted(tuple(random.choices(range(1, 7), k=k)) + held))
        self.rolls_remaining -= 1
        return self.dice

    def _new_turn(self):
        if None not in self.board.values():
            raise GameCompleteError("Game board is complete")
        self.dice =tuple(sorted(random.choices(range(1, 7), k=n_dice)))
        self.rolls_remaining = rolls_per_turn

    def _compute_score(self, cat):
        counter = Counter(self.dice)
        max_count = max(counter.values())
        faces = set(self.dice)
        yahtzee_bonus = False
        match cat:
            case _ if cat in upper_val_map:
                val = upper_val_map[cat]
                total_score = counter[val] * val
            case "toak":
                total_score = sum(self.dice) if max_count >= 3 else 0
            case "foak":
                total_score = sum(self.dice) if max_count >= 4 else 0
            case "fh":
                total_score = 25 if sorted(counter.values()) == [2, 3] else 0
            case "ss":
                straights = [{1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}]
                total_score = 30 if any(s <= faces for s in straights) else 0
            case "ls":
                straights = [{1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}]
                total_score = 40 if any(s <= faces for s in straights) else 0
            case "yahtzee":
                total_score = 50 if max_count == 5 else 0
                return total_score, yahtzee_bonus
            case "chance":
                total_score = sum(self.dice)
            case _:
                raise ValueError(f"Unknown category: {cat}")
        if max_count == 5 and self.board["yahtzee"]:
            total_score += yahtzee_bonus_score
            yahtzee_bonus = True
        return total_score, yahtzee_bonus

    def score(self, cat):
        if self.game_over:
            raise GameCompleteError("Game board is complete")
        if cat not in self.board.keys():
            raise Exception(f"{cat} not a valid category")
        if self.board[cat] is not None:
            raise Exception(f"{cat} already assigned")
        cat_score, yahtzee_bonus = self._compute_score(cat)
        self.board[cat] = cat_score
        self.turn += 1
        points = cat_score # everything earned this step (category + any bonus)
        if cat in upper_val_map:
            # Do not include extra Yahtzee in upper total:
            if yahtzee_bonus:
                self.upper_total += cat_score - yahtzee_bonus_score
            else:
                self.upper_total += cat_score
            # Award the upper bonus on the step that crosses the threshold:
            if self.upper_total >= self.upper_bonus_threshold and not self.upper_bonus_achieved:
                self.upper_bonus_achieved = True
                points += self.upper_bonus_score
        try:
            self._new_turn()
        except GameCompleteError:
            self.game_over = True
            self.rolls_remaining = 0
        return points

    def final_score(self):
        if None in self.board.values():
            raise Exception("Game not over")
        total = 0
        if self.upper_total >= upper_bonus_threshold:
            total += upper_bonus_score
        for val in self.board.values():
            total += val
        return total


class YahtzeeEnv:
    def __init__(self):
        self.game = GameState()
        self.n_actions = 45

    def reset(self):
        self.game = GameState()
        return self._get_obs()

    def _get_obs(self):
        dice = np.bincount(self.game.dice, minlength=7)[1:] / n_dice # represent dice as value counts. Shape 6
        rolls_remaining = self.game.rolls_remaining / rolls_per_turn # Shape 1
        upper_section_total = min(self.game.upper_total, upper_bonus_threshold) / upper_bonus_threshold # Shape 1
        filled_categories = np.array([v is not None for v in self.game.board.values()], dtype=float) # Shape 13
        yahtzee = 1.0 if self.game.board["yahtzee"] == 50 else 0.0 # Has a yahtzee been scored 50?
        return np.hstack([dice, rolls_remaining, upper_section_total, filled_categories, yahtzee]).astype(np.dtype("float32")) # Shape 22

    def valid_actions(self):
        """ returns a one-hot encoded array of action integers that are legal """
        actions = np.zeros(self.n_actions, dtype=np.float32)
        if self.game.rolls_remaining > 0:
            actions[:32] = 1.0
        for i, val in enumerate(self.game.board.values()):
            if val is None:
                actions[i + 32] = 1.0
        return actions

    def _execute_action(self, action):
        if action <= 31: # Re-roll
            held = tuple(self.game.dice[i] for i in range(5) if action & (1 << i))
            self.game.roll(held)
            return 0
        cat = board[action - 32]
        return self.game.score(cat)

    def step(self, action):
        """
        returns observation (what the agent sees each turn) and reward

        `action` is an integer between 0 and 44 (inclusive), each representing an action
        """
        reward = self._execute_action(action)
        obs = self._get_obs()
        return obs, reward
