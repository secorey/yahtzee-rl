""" Vectorized yahtzee environment for RL """

import itertools
from math import factorial
import numpy as np

N_DICE = 5
UPPER_BONUS_THRESHOLD = 63
UPPER_BONUS_SCORE = 35
YAHTZEE_BONUS_SCORE = 50
ROLLS_PER_TURN = 3

ALL_ROLLS = np.array(
    [np.bincount(c, minlength=6)
    for c in itertools.combinations_with_replacement(range(6), N_DICE)],
    dtype=np.int64,
) # (252, 6) - all possible roles represented as value counts


def build_score_table():
    """
    Builds a (252, 13) array mapping unique rolls (represented as value counts)
      to scores for each category
    """
    faces = np.arange(1, 7)
    present = ALL_ROLLS > 0
    total = ALL_ROLLS @ faces
    max_counts = ALL_ROLLS.max(axis=1)

    score_table = np.zeros((len(ALL_ROLLS), 13), dtype=np.int16)

    # Upper section (number categories):
    score_table[:, 0:6] = ALL_ROLLS * faces

    # Lower section:
    score_table[:, 6]  = np.where(max_counts >= 3, total, 0) # Three of a kind
    score_table[:, 7] = np.where(max_counts >= 4, total, 0) # Four of a kind
    score_table[:, 8]  = np.where((max_counts == 3) & (ALL_ROLLS == 2).any(axis=1), 25, 0) 
    small = (present[:, 0:4].all(1) |
             present[:, 1:5].all(1) |
             present[:, 2:6].all(1))
    large = (present[:, 0:5].all(1) |
             present[:, 1:6].all(1))
    score_table[:, 9]  = np.where(small, 30, 0) # Small straight
    score_table[:, 10] = np.where(large, 40, 0) # Large straight
    score_table[:, 11] = np.where(max_counts == 5, 50, 0) # Yahtzee
    score_table[:, 12] = total

    return score_table


SCORE_TABLE = build_score_table() # (252, 13)

KEEPS = np.array([np.bincount(c, minlength=6) # (462, 6) - all possible keeps
                  for k in range(N_DICE + 1)
                  for c in itertools.combinations_with_replacement(range(6), k)])

def build_keep_cdf():
    """
    Builds a (462, 252) array where row k is the CDF over next roll indices
      after keeping KEEPS[k] and rerolling the remaining dice.
    """
    diff = ALL_ROLLS[None, :, :] - KEEPS[:, None, :]   # (462, 252, 6) dice that must come from the reroll
    reachable = (diff >= 0).all(-1)                    # (462, 252) roll s contains keep k
    diff = np.clip(diff, 0, None)
    n_rerolled = diff.sum(-1)                          # (462, 252)
    fact = np.array([factorial(i) for i in range(N_DICE + 1)])
    # Multinomial probability of rolling exactly `diff` with n_rerolled dice
    probs = fact[n_rerolled] / fact[diff].prod(-1) / 6.0 ** n_rerolled
    probs *= reachable
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0  # guard against float round-off
    return cdf

KEEP_CDF = build_keep_cdf()
VALID_KEEP = (KEEPS[None, :, :] <= ALL_ROLLS[:, None, :]).all(-1) # (252, 462)
# If VALID_KEEP[i, j] is True, then on roll ALL_ROLES[i] you can keep KEEPS[j]

class GameCompleteError(Exception):
    """Raised when an action requires an unfilled category but the board is full."""


class VecGameState:
    def __init__(self, n):
        """ n = number of games in the batch """
        self.n = n
        self.board = np.full((n, 13), np.nan)
        self.game_over = np.zeros(n, dtype=bool)
        self.upper_total = np.zeros(n, dtype=np.int16)
        self.upper_bonus_achieved = np.zeros(n, dtype=bool)
        self.turn = np.zeros(n, dtype=np.uint8) # number of completed turns
        self.roll_index = np.zeros(n, dtype=np.int64) # placeholder so the first keep check has a roll
        self._new_turn() # initialize self.roll_index and self.rolls_remaining

    def roll(self, keep):
        """
        - keep is an (n,) array of indices into KEEPS (0-461) 
        - treat a score decision with rolls remaining as a reroll holding all the dice
        """
        if (self.rolls_remaining == 0).any():
            raise Exception("No rolls remaining")
        valid = VALID_KEEP[self.roll_index, keep] # (n,) one entry per game
        if not valid.all():
            games = np.flatnonzero(~valid)
            raise Exception(f"Keep must be a subset of current roll in games {games}")
        u = np.random.random(self.n)
        self.roll_index = (KEEP_CDF[keep] <= u[:, None]).sum(1)

        # self.roll_index = int(np.searchsorted(KEEP_CDF[keep], np.random.random(), side="right"))
        self.rolls_remaining -= 1
        return self.roll_index

    def _new_turn(self):
        if self.game_over.any():
            raise GameCompleteError("Game boards are complete")
        self.rolls_remaining = np.full(self.n, ROLLS_PER_TURN, dtype=np.uint8)
        self.roll(np.zeros(self.n, dtype=np.uint16)) # Roll and keep nothing

    def _compute_score(self, cat):
        """ Returns (score, yahtzee_bonus) given the current roll and a category """
        cat_score = SCORE_TABLE[self.roll_index, cat]
        # Extra Yahtzee bonus: roll is a Yahtzee and the Yahtzee box was already scored as 50
        yahtzee_bonus = (cat != 11) & (SCORE_TABLE[self.roll_index, 11] == 50) & (self.board[:, 11] == 50)
        cat_score[yahtzee_bonus] += YAHTZEE_BONUS_SCORE
        return cat_score, yahtzee_bonus

    def score(self, cat):
        """ cat is an integer (1-13) representing the scoring category index """
        if self.game_over.any():
            raise GameCompleteError("Game boards are complete")
        if ((cat < 0) | (cat > 12)).any():
            raise Exception(f"Invalid scoring category")
        filled = ~np.isnan(self.board[np.arange(self.n), cat]) # (n,) one entry per game
        if filled.any():
            games = np.flatnonzero(filled)
            raise Exception(f"Categories {cat[games]} already assigned in games {games}")
        cat_score, yahtzee_bonus = self._compute_score(cat)
        self.board[np.arange(self.n), cat] = cat_score
        self.turn += 1
        points = cat_score # everything earned this step (category + any bonus)
        # Do not include extra Yahtzee in upper total:
        upper_score = cat_score - YAHTZEE_BONUS_SCORE * yahtzee_bonus
        self.upper_total += np.where(cat < 6, upper_score, 0)
        # Award the upper bonus on the step that crosses the threshold:
        crossed = (self.upper_total >= UPPER_BONUS_THRESHOLD) & ~self.upper_bonus_achieved
        self.upper_bonus_achieved |= crossed
        points += UPPER_BONUS_SCORE * crossed
        # Every game fills one category per step, so they all finish together:
        self.game_over = self.turn == 13
        if self.game_over.all():
            self.rolls_remaining[:] = 0
        else:
            self._new_turn()
        return points


# class VecYahtzeeEnv:
#     def __init__(self):
#         self.game = VecGameState()
#         self.n_actions = 45

#     def reset(self):
#         self.game = VecGameState()
#         return self._get_obs()

#     def _get_obs(self):
#         # dice = np.bincount(self.game.dice, minlength=7)[1:] / n_dice # represent dice as value counts. Shape 6
#         dice = ALL_ROLLS[self.game.roll_index] / N_DICE # Get the dice value counts
#         rolls_remaining = self.game.rolls_remaining / ROLLS_PER_TURN # Shape 1
#         upper_section_total = min(self.game.upper_total, UPPER_BONUS_THRESHOLD) / UPPER_BONUS_THRESHOLD # Shape 1
#         filled_categories = np.array([v is not None for v in self.game.board.values()], dtype=float) # Shape 13
#         yahtzee = 1.0 if self.game.board["yahtzee"] == 50 else 0.0 # Has a yahtzee been scored 50?
#         return np.hstack([dice, rolls_remaining, upper_section_total, filled_categories, yahtzee]).astype(np.dtype("float32")) # Shape 22

#     def valid_actions(self):
#         """ returns a one-hot encoded array of action integers that are legal """
#         actions = np.zeros(self.n_actions, dtype=np.float32)
#         if self.game.rolls_remaining > 0:
#             actions[:32] = 1.0
#         for i, val in enumerate(self.game.board.values()):
#             if val is None:
#                 actions[i + 32] = 1.0
#         return actions

#     def _execute_action(self, action):
#         if action <= 31: # Re-roll
#             held = tuple(self.game.dice[i] for i in range(5) if action & (1 << i))
#             self.game.roll(held)
#             return 0
#         cat = board[action - 32]
#         return self.game.score(cat)

#     def step(self, action):
#         """
#         returns observation (what the agent sees each turn) and reward

#         `action` is an integer between 0 and 44 (inclusive), each representing an action
#         """
#         reward = self._execute_action(action)
#         obs = self._get_obs()
#         return obs, reward
