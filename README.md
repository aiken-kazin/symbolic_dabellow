# symbolic_rl_dabellow_ax_b

This project is a specialization of `equator_src_dabellow_copy` for a single equation family:

`a*x + b = c`, with `a,b,c ∈ Z` and `a != 0`.

It keeps the same RL stack-calculator idea and D2QN training pipeline as the reference, but constrains task generation and script defaults to this domain.

## Scope

- Supported equation type: `axb-cint`
- All training and testing entry points enforce this type.
- Complex/symbolic coefficient modes are disabled.
- Interactive mode also rejects non-integer, non-`ax+b=c` equations.

## Paper-aligned defaults

The defaults are aligned with the integer-linear setup from the paper (`symbolic rl.pdf`, Appendix C reference settings):

- hidden layers: `8000,4000,2000`
- replay memory: `500000`
- online update frequency (`steps_per_epoch`): `4`
- target update skip: `100`
- discount rate: `0.9`
- learning rate: `0.05`
- batch size: `128`
- epsilon schedule: `exp` with `greediness_scale=10`, `greediness_min=0.1`, `greediness_max=1.0`
- rewards:
  - `complete=3`
  - `invalid-action=-1`
  - `numerical-overflow=0`
  - `stack-overflow=-0.25`
  - `stack-penalty=1`
  - `assumptions-penalty=0.25`

## Train

From this directory:

```bash
python train_equation.py --machine_name axb_cint
```

Explicit paper-simple (`R1`) command:

```bash
python train_equation.py \
  --machine_name axb_cint_r1 \
  --equation_type axb-cint \
  --term_size 5 \
  --stack_size 5 \
  --number_base 2 \
  --number_scale 100 \
  --number_relcap 5 \
  --network_hidden_dimensions 8000,4000,2000 \
  --replay_memory_size 500000 \
  --steps_per_epoch 4 \
  --target_update_skip 100 \
  --discount_rate 0.9 \
  --learning_rate 0.05 \
  --batch_size 128 \
  --greediness_scale 10 \
  --greediness_min 0.1 \
  --greediness_max 1 \
  --max_num_epochs 100 \
  --rewards ./rewards_axb_paper.cfg
```

Quick smoke test:

```bash
python train_equation.py \
  --machine_name axb_cint_smoke \
  --training_episodes 1 \
  --epochs_per_episode 200 \
  --network_hidden_dimensions 1000,500 \
  --replay_memory_size 10000 \
  --min_replay_memory_size 256 \
  --batch_size 64
```

## Test

```bash
python test_equation.py \
  --machine_name axb_cint \
  --equation_type axb-cint \
  --test_equation_type axb-cint \
  --epochs all
```

## Interactive solving

`employ_equation.py` is preconfigured for this same equation family and parameterization.
