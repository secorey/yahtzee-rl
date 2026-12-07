""" Vectorized yahtzee environment for RL """

import itertools
from math import factorial
import numpy as np

N_DICE = 5
UPPER_BONUS_THRESHOLD = 63
UPPER_BONUS_SCORE = 35
YAHTZEE_BONUS_SCORE = 100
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
    diff = ALL_ROLLS[None, :, :] - KEEPS[:, None, :] # (462, 252, 6) dice that must come from the reroll
    reachable = (diff >= 0).all(-1) # (462, 252) roll s contains keep k
    diff = np.clip(diff, 0, None)
    n_rerolled = diff.sum(-1) # (462, 252)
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
N_KEEPS = len(KEEPS) # 462
N_POS = 32 # positional keep masks over the 5 sorted dice (bit i set = keep die i)


def build_positional_tables():
    """
    Maps the 32 positional keep actions onto KEEPS:
    - POS_TO_KEEP[r, m] (252, 32): index into KEEPS for applying bitmask m to the sorted dice of roll r
    - POS_VALID[r, m] (252, 32): True if m is the lowest mask that produces that keep, so each
      distinct keep is reachable by exactly one legal action
    """
    keep_lookup = {tuple(k): j for j, k in enumerate(KEEPS)}
    pos_to_keep = np.zeros((len(ALL_ROLLS), N_POS), dtype=np.int64)
    pos_valid = np.zeros((len(ALL_ROLLS), N_POS), dtype=bool)
    for r, counts in enumerate(ALL_ROLLS):
        dice = np.repeat(np.arange(6), counts) # sorted face indices, shape (5,)
        for m in range(N_POS):
            held = dice[[(m >> i) & 1 == 1 for i in range(N_DICE)]]
            pos_to_keep[r, m] = keep_lookup[tuple(np.bincount(held, minlength=6))]
        _, first = np.unique(pos_to_keep[r], return_index=True)
        pos_valid[r, first] = True
    return pos_to_keep, pos_valid

POS_TO_KEEP, POS_VALID = build_positional_tables()

IS_YAHTZEE = SCORE_TABLE[:, 11] == 50 # (252,) True if the roll is five of a kind
YAHTZEE_FACE = ALL_ROLLS.argmax(axis=1) # (252,) face index (0-5) of the most common die
UPPER = np.arange(13) < 6 # (13,) Upper section categories
LOWER = ~UPPER # (13,) Lower section categories
# Fixed-score lower categories that a Joker fills at full value (3/4 of a kind and Chance
# already score the dice total for any Yahtzee)
JOKER_FIXED_SCORES = {8: 25, 9: 30, 10: 40}

class GameCompleteError(Exception):
    """Raised when an action requires an unfilled category but the board is full."""


class VecGameState:
    def __init__(self, n, rng=None):
        """
        - n = number of games in the batch
        - rng is an optional np.random.Generator used for dice rolls (a fresh unseeded one if None)
        """
        self.n = n
        self.rng = rng if rng is not None else np.random.default_rng()
        self.board = np.full((n, 13), np.nan)
        self.game_over = np.zeros(n, dtype=bool)
        self.upper_total = np.zeros(n, dtype=np.int16)
        self.upper_bonus_achieved = np.zeros(n, dtype=bool)
        self.turn = np.zeros(n, dtype=np.uint8) # number of completed turns
        self.roll_index = np.zeros(n, dtype=np.int64) # placeholder so the first keep check has a roll
        self.waiting = np.full(n, np.False_) # Rows that have scored early and are waiting for others to finish
        self._new_turn() # initialize self.roll_index and self.rolls_remaining

    def roll(self, keep, rows=None):
        """
        - keep is an (n,) array of indices into KEEPS (0-461) 
        - rows is an optional (n,) boolean mask
        """
        if rows is None:
            rows = np.ones(self.n, dtype=bool)
        if self.rolls_remaining == 0:
            raise Exception("No rolls remaining")
        keep_r = keep[rows]
        valid = VALID_KEEP[self.roll_index[rows], keep_r] # (n,) one entry per game
        if not valid.all():
            games = np.flatnonzero(rows)[~valid]
            raise Exception(f"Keep must be a subset of current roll in games {games}")
        u = self.rng.random(keep_r.shape[0])
        self.roll_index[rows] = (KEEP_CDF[keep_r] <= u[:, None]).sum(1)
        self.rolls_remaining -= 1
        return self.roll_index

    def _new_turn(self):
        if self.game_over.any():
            raise GameCompleteError("Game boards are complete")
        self.rolls_remaining = ROLLS_PER_TURN
        self.roll(np.zeros(self.n, dtype=np.uint16)) # Roll and keep nothing

    def _end_turn(self):
        """ Called once every game has scored this turn """
        self.waiting[:] = False
        # Every game scores exactly once per turn, so they all finish together:
        self.game_over = self.turn == 13
        if self.game_over.all():
            self.rolls_remaining = 0
        else:
            self._new_turn()

    def _joker(self, rows):
        """
        (k,) bool: Joker rules are in effect for the games selected by `rows`, i.e. the current
        roll is a Yahtzee and the Yahtzee box has already been filled (with 50 or 0)
        """
        return IS_YAHTZEE[self.roll_index[rows]] & ~np.isnan(self.board[rows, 11])

    def legal_categories(self, rows=None):
        """
        (k, 13) bool mask of categories the games selected by `rows` may score in.
        Normally any open category. Under Joker rules:
          1. the matching Upper box if it is open, otherwise
          2. any open Lower box, otherwise
          3. any open Upper box (scored as zero)
        """
        if rows is None:
            rows = np.ones(self.n, dtype=bool)
        open_ = np.isnan(self.board[rows]) # (k, 13)
        joker = self._joker(rows)
        if not joker.any():
            return open_
        k = np.arange(open_.shape[0])
        face = YAHTZEE_FACE[self.roll_index[rows]]
        upper_open = open_[k, face] # (k,)
        lower_open = (open_ & LOWER).any(1) # (k,)
        joker_mask = np.where(
            upper_open[:, None], np.arange(13) == face[:, None], # 1. matching Upper box
            np.where(lower_open[:, None], open_ & LOWER,           # 2. any open Lower box
                     open_ & UPPER))                               # 3. zero in an open Upper box
        return np.where(joker[:, None], joker_mask, open_)

    def _compute_score(self, cat, rows):
        """
        Returns (score, yahtzee_bonus) given the current rolls and a categories
        cat is a (k,) array of categories for the k games selected by `rows`
        """
        roll = self.roll_index[rows]
        cat_score = SCORE_TABLE[roll, cat]
        # Joker rules: a Yahtzee fills Full House / Small Straight / Large Straight at full value
        joker = self._joker(rows)
        for c, value in JOKER_FIXED_SCORES.items():
            cat_score[joker & (cat == c)] = value
        # Extra Yahtzee bonus: roll is a Yahtzee and the Yahtzee box was already scored as 50
        yahtzee_bonus = (cat != 11) & IS_YAHTZEE[roll] & (self.board[rows, 11] == 50)
        cat_score[yahtzee_bonus] += YAHTZEE_BONUS_SCORE
        return cat_score, yahtzee_bonus

    def score(self, cat, rows=None):
        """
        cat is an (n,) array of category indices (0-12)
        Returns (n,) points earned this step, 0 for games that didn't score
        """
        if rows is None:
            rows = np.ones(self.n, dtype=bool)
        idx = np.flatnonzero(rows)
        if self.game_over[idx].any():
            raise GameCompleteError("Game boards are complete")
        if self.waiting[idx].any():
            raise Exception(f"Games {idx[self.waiting[idx]]} already scored this turn")
        cat_r = cat[rows]
        if ((cat_r < 0) | (cat_r > 12)).any():
            raise Exception(f"Invalid scoring category")
        filled = ~np.isnan(self.board[idx, cat_r])
        if filled.any():
            raise Exception(f"Categories {cat_r[filled]} already assigned in games {idx[filled]}")
        illegal = ~self.legal_categories(rows)[np.arange(len(idx)), cat_r]
        if illegal.any():
            raise Exception(f"Joker rules forbid categories {cat_r[illegal]} in games {idx[illegal]}")

        cat_score, yahtzee_bonus = self._compute_score(cat_r, rows)
        self.board[idx, cat_r] = cat_score
        self.turn[idx] += 1
        # Do not include extra Yahtzee in upper total:
        upper_score = cat_score - YAHTZEE_BONUS_SCORE * yahtzee_bonus
        self.upper_total[idx] += np.where(cat_r < 6, upper_score, 0).astype(np.int16)
        # Award the upper bonus on the step that crosses the threshold:
        crossed = (self.upper_total[idx] >= UPPER_BONUS_THRESHOLD) & ~self.upper_bonus_achieved[idx]
        self.upper_bonus_achieved[idx] |= crossed

        points = np.zeros(self.n, dtype=np.int16)
        points[idx] = cat_score + UPPER_BONUS_SCORE * crossed
        self.waiting[idx] = True

        if self.waiting.all():
            self._end_turn()

        return points


class VecYahtzeeEnv:
    def __init__(self, n, seed=None):
        """ seed makes the dice rolls reproducible; None gives a different sequence each run """
        self.rng = np.random.default_rng(seed)
        self.game = VecGameState(n, self.rng)
        self.n = n
        self.n_actions = N_POS + 13 # 32 positional keeps + 13 scoring categories

    def reset(self):
        self.game = VecGameState(self.n, self.rng) # reuse the rng so later games continue the same stream
        return self._get_obs()

    def _get_obs(self):
        dice = ALL_ROLLS[self.game.roll_index] / N_DICE # Get the dice value counts. shape (n, N_DICE)
        rolls_remaining = np.full(self.game.n, self.game.rolls_remaining / ROLLS_PER_TURN)
        upper_section_total = np.minimum(self.game.upper_total, UPPER_BONUS_THRESHOLD) / UPPER_BONUS_THRESHOLD # (n,)
        filled_categories = (~np.isnan(self.game.board)).astype(np.float32) # (n, 13)
        yahtzee = (self.game.board[:, 11] == 50).astype(np.float32) # Has a yahtzee been scored 50? shape (n,)
        return np.column_stack([dice, rolls_remaining, upper_section_total, filled_categories, yahtzee]).astype(np.float32) # (n, 22)

    def valid_actions(self):
        """
        Returns an (n, n_actions) mask of legal actions, 1.0 = legal.
        - Actions 0..N_POS-1 are keeps: bitmasks over the sorted dice (bit i set = keep die i).
          Legal when the game has rolls remaining and the mask is the first one producing its
          keep (duplicates like "keep the first 3" vs "keep the second 3" are masked out)
        - Actions N_POS.. are scoring categories, legal when the category is unfilled and
          allowed by the Joker rules
        """
        actions = np.zeros((self.n, self.n_actions), dtype=np.float32)
        actions[:, :N_POS] = POS_VALID[self.game.roll_index] & (self.game.rolls_remaining > 0)
        actions[:, N_POS:] = self.game.legal_categories() # (n, 13)
        return actions

    def active(self):
        """ (n,) bool mask of games that need a decision this step """
        return ~self.game.waiting & ~self.game.game_over

    def _execute_action(self, action):
        """ action is an (n,) int array """
        g = self.game
        act = self.active()
        is_keep = act & (action < N_POS)
        is_score = act & (action >= N_POS)
        reward = np.zeros(self.n, dtype=np.float32)
        if is_keep.any():
            # Clamp non-keep actions so the lookup stays in range; those rows are excluded by is_keep
            pos = np.where(is_keep, action, 0)
            g.roll(POS_TO_KEEP[g.roll_index, pos], is_keep)
        if is_score.any():
            reward += g.score(action - N_POS, is_score)
        return reward

    def step(self, action):
        """
        action: (n,) ints in [0, n_actions); 0..31 are positional keeps, 32..44 are categories.
        Entries for inactive games are ignored.
        Returns obs (n, 22), reward (n,), active (n,) mask for the next step, done (bool)
        """
        reward = self._execute_action(action)
        return self._get_obs(), reward, self.active(), self.game.game_over.all()
