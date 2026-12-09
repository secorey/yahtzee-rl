# yahtzee-rl
Reinforcement learning model to play the game of Yahtzee


**Hyperparameter sweeps**

```bash
total_games=5120000
lr=0.001
beta=0.15
batch_size=1024
hidden_dim=(256 512)
lam=(0.9 0.95 0.98) # Worst: 0.98
ppo_epochs=(4 8) # Best: 4
beta_end=(0 0.01)
```

Theoretical max average score: 254.5896

Worst scores:
- model_215_78d3398d.pt: hd 512, lam 0.98, pe 8, be 0
- model_219_39beb15a.pt: hd 256, lam 0.98, pe 8, be 0
- model_224_d2eb6914.pt: hd 512, lam 0.98, pe 8, be 0.01
Best scores:
- model_246_cfa970c2.pt: hd 256, lam 0.9, pe 4, be 0.01
- model_246_5649dffd.pt: hd 256, lam 0.9, pe 4, be 0
- model_246_d4cc576e.pt: hd 256, lam 0.95, pe 4, be 0.01
- model_245_7a51df83.pt: hd 256, lam 0.95, pe 4, be 0
- model_245_a3704e64.pt: hd 512, lam 0.9, pe 4, be 0.01
- model_246_13736aa1.pt: hd 512, lam 0.9, pe 4, be 0

With annealing of learning rate, best score is 248

