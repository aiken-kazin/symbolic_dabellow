#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import datetime
import os

import torch

import rlenv
import rlenv.platforms

from dwutil.conversion import list_from_str
from util_d2qn import generate_hidden_layer_code, generate_greediness_schedule
from util_equation import generate_equation_environment, generate_equation_generator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Minimal trainer for integer equations of the form a*x + b = c."
    )
    parser.add_argument("--machine_name", default="axb_cint")
    parser.add_argument("--data_directory", default="./runs")
    parser.add_argument("--training_episodes", type=int, default=1)
    parser.add_argument("--epochs_per_episode", type=int, default=5000)
    parser.add_argument("--network_hidden_dimensions", default="8000,4000,2000")
    parser.add_argument("--replay_memory_size", type=int, default=500000)
    parser.add_argument("--min_replay_memory_size", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--num_threads", type=int, default=1)
    parser.add_argument("--verbosity", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.data_directory, exist_ok=True)

    hidden_dims = list_from_str(args.network_hidden_dimensions, type=int)
    layer_code = generate_hidden_layer_code(hidden_dims)

    # Fixed, minimal problem setup: integer a*x+b=c only.
    series_params = {
        "machine_name": args.machine_name,
        "equation_type": "axb-cint",
        "term_size": 5,
        "stack_size": 5,
        "variable": "x",
        "number_code": rlenv.envs.NUMBER_CODE_POSITION | rlenv.envs.NUMBER_CODE_VALUE,
        "number_base": 2,
        "number_scale": 100,
        "number_complex": False,
        "number_absmax": 5,
        "number_denominator_absmax": float("inf"),
        "number_strlenmax": float("inf"),
        "disable_rational_powers": False,
        "shuffle_terms": False,
        "equation_force_cancel": False,
        "equation_max_branches": float("inf"),
        "processing_timeout": 10,
        "network_hidden_dimensions": hidden_dims,
        "layer_code": layer_code,
        "network_type": "d2qn",
        "data_type": torch.float32,
        "mask_invalid_actions": True,
        "discount_rate": 0.9,
        "steps_per_epoch": 4,
        "target_update_skip": 100,
        "target_update_fraction": 1.0,
        "double_q_learning": False,
        "max_num_epochs": 100,
        "gradient_type": "sgd",
        "learning_rate": args.learning_rate,
        "adap_learning_rate_min": 0.001,
        "adap_learning_rate_max": 0.001,
        "adap_learning_rate_exp": 1.0,
        "batch_size": args.batch_size,
        "momentum": 0.0,
        "denominator_momentum": 0.99,
        "denominator_min": 1.0e-8,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "weight_decay": 0.0,
        "replay_memory_size": args.replay_memory_size,
        "min_replay_memory_size": args.min_replay_memory_size,
        "replay_force_last_transitions": False,
        "experience_prioritization": False,
        "experience_prioritization_alpha": 0.5,
        "experience_prioritization_beta": "0.5",
        "greedy_action_sampling": True,
        "greediness_schedule": None,
        "greediness_scale": 10.0,
        "greediness_min": 0.1,
        "greediness_max": 1.0,
        "rewards": {
            "complete": 3,
            "invalid-action": -1,
            "numerical-overflow": 0,
            "stack-overflow": -0.25,
            "stack-penalty": 1,
            "assumptions-penalty": 0.25,
        },
        # Needed for schedule naming/id generation compatibility.
        "replay_memory_capacity": args.replay_memory_size,
    }

    environment, online_net = generate_equation_environment(series_params, identifier="/solver/")
    eqn_generator = generate_equation_generator("axb-cint", variable="x")

    platform = rlenv.platforms.D2QPlatform(
        environment=environment,
        network=online_net,
        task_generator=eqn_generator,
        loss_function=torch.nn.MSELoss(reduction="mean"),
        use_wang_loss_extension=False,
        discount_rate=series_params["discount_rate"],
        replay_memory_size=series_params["replay_memory_size"],
        min_replay_memory_size=series_params["min_replay_memory_size"],
        replay_force_last_transitions=series_params["replay_force_last_transitions"],
        use_experience_prioritization=series_params["experience_prioritization"],
        experience_prioritization_alpha=series_params["experience_prioritization_alpha"],
        experience_prioritization_beta=rlenv.util.Schedule.create_from_specs(
            *series_params["experience_prioritization_beta"].split(",")
        ),
        steps_per_epoch=series_params["steps_per_epoch"],
        target_update_skip=series_params["target_update_skip"],
        target_update_fraction=series_params["target_update_fraction"],
        use_double_q_learning=series_params["double_q_learning"],
        max_num_epochs=series_params["max_num_epochs"],
        batch_size=series_params["batch_size"],
        gradient_type=series_params["gradient_type"],
        learning_rate=series_params["learning_rate"],
        adap_learning_rate_min=series_params["adap_learning_rate_min"],
        adap_learning_rate_max=series_params["adap_learning_rate_max"],
        adap_learning_rate_exp=series_params["adap_learning_rate_exp"],
        gradient_momentum=series_params["momentum"],
        gradient_denominator_momentum=series_params["denominator_momentum"],
        gradient_denominator_min=series_params["denominator_min"],
        gradient_adam_betas=(series_params["adam_beta1"], series_params["adam_beta2"]),
        weight_decay=series_params["weight_decay"],
        greedy_action_sampling=series_params["greedy_action_sampling"],
        greediness_schedule=generate_greediness_schedule(series_params),
        adap_greediness_min=series_params["greediness_min"],
        adap_greediness_max=series_params["greediness_max"],
        adap_greediness_exp=series_params["greediness_scale"],
        mask_invalid_actions=series_params["mask_invalid_actions"],
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        num_cpu_threads=args.num_threads,
        verbosity=args.verbosity,
    )

    platform_id = platform.generate_id()
    if platform_id.endswith("-t0"):
        platform_id = platform_id[:-3]
    base_id = f"{args.machine_name}-TS5-SS5-{layer_code}-{platform_id}"
    initial_file = os.path.join(args.data_directory, f"{base_id}-t0.pt")
    platform.save_to_file(initial_file)
    print(f"Saved initial snapshot: {initial_file}")

    start_time = datetime.datetime.now().replace(microsecond=0)
    for episode in range(1, args.training_episodes + 1):
        platform.train(args.epochs_per_episode)
        epoch = platform.training_epoch_count
        snapshot_file = os.path.join(args.data_directory, f"{base_id}-t{epoch}.pt")
        platform.save_to_file(snapshot_file)

        solved = platform.solved_tasks_count
        total = max(platform.episode_count, 1)
        success_rate = solved / total
        print(
            f"[episode {episode}/{args.training_episodes}] "
            f"epochs={epoch} solved={solved}/{total} success_rate={success_rate:.4f}"
        )
        print(f"snapshot={snapshot_file}")

    end_time = datetime.datetime.now().replace(microsecond=0)
    print(f"Finished training in {end_time - start_time}")


if __name__ == "__main__":
    main()
