# yahtzee-rl
Reinforcement learning model to play the game of Yahtzee

This repository attempts to train a reinforcement deep learning model to play the game of Yahtzee. While the optimal strategy for this game has already been solved (e.g., [this report](https://wstomv.win.tue.nl/publications/yahtzee-report-unfinished.pdf), showing that the average score of optimal play is ~254.6), the present repository exemplifies that deep learning can achieve near-perfect play in less than 30 minutes of training. The best average score that this model produced is 252, so further optimization is needed. 

## Environment

`game_vectorized.py` implements Yahtzee in NumPy, including the upper section bonus, Yahtzee bonuses, and Joker rules. It plays a whole batch of games in lockstep instead of one at a time, which speeds up training in two ways:

- Each step updates every game with array operations rather than a Python loop. Category scores and reroll probabilities are precomputed, so scoring and rolling are mostly table lookups.
- The model picks moves for all games in a single forward pass, so the GPU isn't called once per game.

There are 475 actions: 462 possible sets of dice to keep, plus the 13 scoring categories.

## Training

`train.py` trains the model with PPO. The main pieces are:

- **Model:** a small MLP (two hidden layers of 256) with a policy head and a value head
- **Rollout:** plays a batch of 1024 games, sampling moves from the current policy
- **Advantages:** computed with GAE
- **Update:** several epochs of clipped PPO on minibatches, with an entropy bonus that decays over training. The learning rate can also be decayed with `--lr-end`.
- **Evaluation:** plays greedily (always taking the most likely move) throughout training, then for 100,000 games at the end

```bash
python train.py --max-iters 5000 --lr-end 0.0001
```

Run `python train.py --help` for all options, or use `submit.sh` to train through Slurm.

# Sweeps

While this model is small enough to be trained on a CPU, training time is significantly improved using a GPU. Even a modest GPU, such as an L40S, can train up to three models at a time without any performance degradation. This makes hyperparemeter sweeps much cheaper. `sweep.sh` provides an example Slurm batch scriptto do so.

## Playing

Once you have trained a model, you can watch how it plays a game in real time:

```bash
python play.py # play yourself
python play.py --model models/<model>.pt # watch a model play
python play.py --model models/<model>.pt --human # play with hints from a model
```
