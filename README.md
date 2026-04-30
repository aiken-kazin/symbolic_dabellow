# Minimal `ax+b=c` Trainer

This project is reduced to one goal:

- train an RL solver for integer equations `a*x + b = c` (`a,b,c ∈ Z`, `a != 0`)
- print training success after each episode

## Run

```bash
cd /Users/aikenkazin/all_projects/RL/dabellow/symbolic_rl_dabellow_ax_b
pip install -r requirements.txt
python train_equation.py --machine_name axb_cint_smoke --training_episodes 1 --epochs_per_episode 200 --network_hidden_dimensions 1000,500 --replay_memory_size 10000 --min_replay_memory_size 256 --batch_size 64
```

## Result

During training, the script prints:

- `solved=<n>/<m>`
- `success_rate=<value>`
- snapshot path for each episode

Snapshots are written to `./runs` by default.
