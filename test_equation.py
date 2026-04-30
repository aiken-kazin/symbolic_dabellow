#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Example calls:
#   - python3 test_equation.py --folder saved --machine_name axb_cint --network_hidden_dimensions 8000,4000,2000 --mask_invalid_actions --replay_memory_capacity 500000 --target_update_skip 100 --learning_rate 0.05 --batch_size 128 --greediness_scale 10 --greediness_min 0.1 --equation_type axb-cint --num_test_tasks 500 --test_evaluation_mode greedy
# 
"""
Created on Thu Apr  7 13:18:20 2022

@author: dabelow
"""

import math
import sys
import datetime
import os
import glob
import re
import argparse

import numpy as np
import torch

from dwutil.conversion import list_from_str, minstr
from dwutil.timing import time_limit

import isympy
import rlenv

import traceback
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import smtplib
import ssl
from platform import node

from util_d2qn import get_data_directory, \
                      generate_machine_id, \
                      generate_hidden_layer_code, \
                      generate_epsilon_schedule, \
                      generate_greediness_schedule, \
                      find_available_snapshots, \
                      select_epochs
from util_equation import generate_equation_environment, \
                          generate_equation_generator, \
                          SUPPORTED_EQUATION_TYPES, \
                          generate_solution_generator


parser = argparse.ArgumentParser()
parser.add_argument("--data_directory", default = None)
parser.add_argument("--folder", default = None)

parser.add_argument("--machine_name", "test")
parser.add_argument("--term_size", type = int, default = 5)
parser.add_argument("--stack_size", type = int, default = 5)
parser.add_argument("--network_hidden_dimensions", default = "8000,4000,2000")
parser.add_argument("--network_type", default = "d2qn")
parser.add_argument("--data_type", default = "f32")

parser.add_argument("--mask_invalid_actions", dest = "mask_invalid_actions", action = 'store_true')
parser.set_defaults(mask_invalid_actions = False)
parser.add_argument("--replay_memory_capacity", type = int, default = 500000)
parser.add_argument("--replay_force_last_transitions", dest = "replay_force_last_transitions", action = 'store_true')
parser.set_defaults(replay_force_last_transitions = False)
parser.add_argument("--use_experience_prioritization", default = False)
parser.add_argument("--experience_prioritization_alpha", default = "0.5")
parser.add_argument("--experience_prioritization_beta", default = "0.5")
parser.add_argument("--monitor_all_transitions", dest = "monitor_all_transitions", action = "store_true")
parser.set_defaults(monitor_all_transitions = False)
parser.add_argument("--transition_monitor_frequency", type = int, default = 1)
parser.add_argument("--transition_monitor_count", default = None)

parser.add_argument("--steps_per_epoch", type = int, default = 4)
parser.add_argument("--target_update_skip", type = int, default = 100)
parser.add_argument("--target_update_fraction", type = float, default = 1)
parser.add_argument("--use_double_q_learning", dest = 'use_double_q_learning', action = 'store_true')
parser.set_defaults(use_double_q_learning = False)
parser.add_argument("--discount_rate", type = float, default = 0.9)

parser.add_argument("--loss_function", default = "MSE+mean")
parser.add_argument("--use_wang_loss_extension", dest = "use_wang_loss_extension", action = 'store_true')
parser.set_defaults(use_wang_loss_extension = False)
parser.add_argument("--gradient_type", default = "sgd")
parser.add_argument("--learning_rate", default = '0.05')
parser.add_argument("--adap_learning_rate_min", type = float, default = 0.001)
parser.add_argument("--adap_learning_rate_max", type = float, default = 0.001)
parser.add_argument("--adap_learning_rate_exp", type = float, default = 1.0)
parser.add_argument("--batch_size", type = int, default = 128)
parser.add_argument("--gradient_momentum", type = float, default = 0)
parser.add_argument("--gradient_denominator_momentum", type = float, default = 0)
parser.add_argument("--gradient_denominator_min", type = float, default = 0)
parser.add_argument("--gradient_adam_betas", default = "0.9,0.999")
parser.add_argument("--weight_decay", type = float, default = 0)

parser.add_argument("--use_lookahead_tree", dest = 'use_lookahead_tree', action = 'store_true')
parser.set_defaults(use_lookahead_tree = False)
parser.add_argument("--lookahead_width", type = int, default = 0)
parser.add_argument("--lookahead_depth", type = int, default = 1)
parser.add_argument("--lookahead_frequency", type = float, default = 1.0)
parser.add_argument("--lookahead_collapse_threshold", type = float, default = 0.0)

parser.add_argument("--singular_action_test_rate", type = float, default = 1.0)

parser.add_argument("--shuffle_terms", dest = 'shuffle_terms', action = 'store_true')
parser.set_defaults(shuffle_terms = False)

parser.add_argument("--greedy_action_sampling", dest = 'greedy_action_sampling', action = 'store_true')
parser.add_argument("--softmax_action_sampling", dest = 'greedy_action_sampling', action = 'store_false')
parser.set_defaults(greedy_action_sampling = True)
parser.add_argument("--greediness_schedule", default = None)
parser.add_argument("--greediness_scale", type = float, default = 10)
parser.add_argument("--greediness_min", type = float, default = 0.1)
parser.add_argument("--greediness_max", type = float, default = 1)

parser.add_argument("--number_code", type = int, default = rlenv.envs.NUMBER_CODE_POSITION | rlenv.envs.NUMBER_CODE_VALUE)
parser.add_argument("--number_base", type = int, default = 2)
parser.add_argument("--number_scale", type = float, default = 100)
parser.add_argument("--number_complex", dest = 'number_complex', action = 'store_true')
parser.set_defaults(number_complex = False)
parser.add_argument("--number_absmax", type = float, default = 5)
parser.add_argument("--number_denominator_absmax", type = float, default = math.inf)
parser.add_argument("--number_strlenmax", type = float, default = math.inf)
parser.add_argument("--disable_rational_powers", dest = 'disable_rational_powers', action = 'store_true')
parser.set_defaults(disable_rational_powers = False)
parser.add_argument("--symbols_parentheses_first", dest = 'symbols_parentheses_first', action = 'store_true')
parser.set_defaults(symbols_parentheses_first = False)
parser.add_argument("--old_push_term_convention", dest = 'old_push_term_convention', action = 'store_true')
parser.set_defaults(old_push_term_convention = False)
parser.add_argument("--disable_pow_on_equation", dest = 'disable_pow_on_equation', action = 'store_true')
parser.set_defaults(disable_pow_on_equation = False)
parser.add_argument("--action_pow_on_equation", dest = 'action_pow_on_equation', action = 'store_true')
parser.set_defaults(action_pow_on_equation = False)

parser.add_argument("--epochs", default = "all")

parser.add_argument("--equation_type", default = "axb-cint")
parser.add_argument("--equation_force_cancel", dest = "equation_force_cancel", action = 'store_true')
parser.set_defaults(equation_force_cancel = False)
parser.add_argument("--test_equation_type", default = None)
parser.add_argument("--test_mode", default = "")
parser.add_argument("--equation_parameter", default = None)
parser.add_argument("--equation_domain_measure", default = None)
parser.add_argument("--equation_complexity_measure", default = None)
parser.add_argument("--equation_finished_measure", default = None)
parser.add_argument("--equation_max_branches", type = float, default = math.inf)
parser.add_argument("--num_test_tasks", type = int, default = 500)
parser.add_argument("--test_evaluation_mode", default = "like_training")
parser.add_argument("--test_time_limit", type = int, default = 0)
parser.add_argument("--test_step_evaluator", default = None)
parser.add_argument("--test_step_evaluator_admit_unknown", dest = "test_step_evaluator_admit_unknown", action = 'store_true')
parser.set_defaults(test_step_evaluator_admit_unknown = False)
parser.add_argument("--record_task_states", dest = "record_task_states", action = "store_true")
parser.set_defaults(record_task_states = False)
parser.add_argument("--verbosity", type = int, default = 0)
parser.add_argument("--processing_timeout", type = int, default = 0)

# adversarial generator params
parser.add_argument("--adversarial_solution_type", default = "crat")
parser.add_argument("--adversarial_stack_size", type = int, default = None)
parser.add_argument("--adversarial_number_base", type = int, default = None)
parser.add_argument("--adversarial_number_scale", type = float, default = None)
parser.add_argument("--adversarial_number_relcap", type = float, default = None)

parser.add_argument("--adversarial_replay_memory_size", type = int, default = None)
parser.add_argument("--adversarial_min_replay_memory_size", type = int, default = None)
parser.add_argument("--adversarial_replay_force_last_transitions", type = bool, default = None)

parser.add_argument("--adversarial_step_per_epoch", type = int, default = None)
parser.add_argument("--adversarial_target_update_skip", type = int, default = None)
parser.add_argument("--adversarial_target_update_fraction", type = float, default = None)
parser.add_argument("--adversarial_double_q_learning", dest = 'double_q_learning', action = 'store_true')
parser.set_defaults(adversarial_double_q_learning = None)

parser.add_argument("--adversarial_discount_rate", type = float, default = None)
parser.add_argument("--adversarial_max_num_epochs", type = int, default = None)
parser.add_argument("--adversarial_greedy_action_sampling", dest = "adversarial_greedy_action_sampling", action = "store_true")
parser.set_defaults(adversarial_greedy_action_sampling = None)
parser.add_argument("--adversarial_greediness_schedule", default = None)
parser.add_argument("--adversarial_greediness_scale", type = float, default = None)
parser.add_argument("--adversarial_greediness_min", type = float, default = None)
parser.add_argument("--adversarial_greediness_max", type = float, default = None)

parser.add_argument("--adversarial_network_hidden_dimensions", default = None)

parser.add_argument("--adversarial_rewards", default = None)

parser.add_argument("--adversarial_gradient_type", default = None)
parser.add_argument("--adversarial_learning_rate", default = None)
parser.add_argument("--adversarial_adap_learning_rate_min", type = float, default = None)
parser.add_argument("--adversarial_adap_learning_rate_max", type = float, default = None)
parser.add_argument("--adversarial_adap_learning_rate_exp", type = float, default = None)
parser.add_argument("--adversarial_batch_size", type = int, default = None)

parser.add_argument("--adversarial_submission_restrictions", default = "")
parser.add_argument("--adversarial_action_push_random", action = 'store_true')
parser.set_defaults(adversarial_action_push_random = False)

parser.add_argument("--email_notification", default = "lennartjustin.dabelow@riken.jp")

args = parser.parse_args()

if args.equation_type not in SUPPORTED_EQUATION_TYPES:
    supported = ", ".join(SUPPORTED_EQUATION_TYPES)
    raise ValueError(f"Unsupported equation type '{args.equation_type}' in this project. Supported: {supported}")
if args.equation_parameter is not None:
    raise ValueError("This project only supports integer equations a*x+b=c and does not use --equation_parameter.")
if args.number_complex:
    raise ValueError("This project only supports integer coefficients a,b,c (real-valued). Do not enable --number_complex.")

# convert args
if args.data_type == "f32":
    args.data_type = torch.float32
elif args.data_type == "f64":
    args.data_type = torch.float64
else:
    raise ValueError(f"Invalid data type '{args.data_type}'.")
    
if args.test_equation_type is None:
    args.test_equation_type = args.equation_type
if args.test_equation_type not in SUPPORTED_EQUATION_TYPES:
    supported = ", ".join(SUPPORTED_EQUATION_TYPES)
    raise ValueError(f"Unsupported test equation type '{args.test_equation_type}' in this project. Supported: {supported}")
    
args.network_hidden_dimensions = list_from_str(args.network_hidden_dimensions, type = int)

if not args.learning_rate.startswith('adaptive:'):
    args.learning_rate = float(args.learning_rate)
if args.adversarial_learning_rate and not args.adversarial_learning_rate.startswith('adaptive'):
    args.adversarial_learning_rate = float(args.adversarial_learning_rate)
    
args.gradient_adam_betas = list_from_str(args.gradient_adam_betas, type = float)

# generate params from args
seriesParams = vars(args)
seriesParams["layer_code"] = generate_hidden_layer_code(args.network_hidden_dimensions)
#seriesParams["greediness_schedule"] = f"exp,{seriesParams['greediness_scale']},{seriesParams['greediness_min']}"
#if 'greediness_max' in seriesParams and seriesParams['greediness_max'] < 1:
#    seriesParams['greediness_schedule'] += f",{seriesParams['greediness_max']}"

# generate id
baseId = generate_machine_id(seriesParams)
print(f"base ID: {baseId}")

# scan for available snapshots
dataDir = get_data_directory(seriesParams)
print(f"data directory: {dataDir}")
snapshotEpochs = find_available_snapshots(dataDir, baseId)
selectedEpochs = select_epochs(snapshotEpochs, args.epochs)
if len(selectedEpochs) > 0:
    print(f"selected epochs: {selectedEpochs}")
else:
    print("No epochs selected.")
    sys.exit(0)

# create environment
environment, onlineNet = generate_equation_environment(seriesParams, identifier = '/solver/')

# create equation generator
def __state_pattern_format(pattern):
    if isinstance(pattern, rlenv.tasks.ComEquationPattern):
        return pattern.str_lhs.replace('#', 'N').replace('@', 'C') + " = " + pattern.str_rhs.replace('#', 'N').replace('@', 'C')
    else:
        return str(pattern)

if False: # old version, fixed patterns (term size <= 5)
    statePatterns = [
            rlenv.tasks.ComEquationPattern("#", "#", symmetrize = True, class_name = "solved"),
            rlenv.tasks.ComEquationPattern("@", "#", symmetrize = True, class_name = "solved"),
            rlenv.tasks.ComEquationPattern("@", "@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#+@", "#", symmetrize = True, class_name = "linear-numeric"),
            rlenv.tasks.ComEquationPattern("#+@", "@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#+@", "#+@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#*@", "#", symmetrize = True, class_name = "linear-numeric"),
            rlenv.tasks.ComEquationPattern("#*@", "@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#*@", "#+@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#*@", "#*@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#+#*@", "#", symmetrize = True, class_name = "linear-numeric"),
            rlenv.tasks.ComEquationPattern("#+#*@", "@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#+#*@", "#+@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#+#*@", "#*@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("#+#*@", "#+#*@", symmetrize = True, class_name = "linear-linear"),
            rlenv.tasks.ComEquationPattern("@^#", "#", symmetrize = True, class_name = "power-numeric"),
            rlenv.tasks.ComEquationPattern("@^#", "@", symmetrize = True, class_name = "power-linear"),
            rlenv.tasks.ComEquationPattern("@^#", "#+@", symmetrize = True, class_name = "power-linear"),
            rlenv.tasks.ComEquationPattern("@^#", "#*@", symmetrize = True, class_name = "power-linear"),
            rlenv.tasks.ComEquationPattern("@^#", "#+#*@", symmetrize = True, class_name = "power-linear"),
            rlenv.tasks.ComEquationPattern("@^#", "@^#", symmetrize = True, class_name = "power-power"),
            rlenv.tasks.ComEquationPattern("#*@^#", "#", symmetrize = True, class_name = "mulpower-numeric"),
            rlenv.tasks.ComEquationPattern("#*@^#", "@", symmetrize = True, class_name = "mulpower-linear"),
            rlenv.tasks.ComEquationPattern("#*@^#", "#+@", symmetrize = True, class_name = "mulpower-linear"),
            rlenv.tasks.ComEquationPattern("#*@^#", "#*@", symmetrize = True, class_name = "mulpower-linear"),
            rlenv.tasks.ComEquationPattern("#*@^#", "#+#*@", symmetrize = True, class_name = "mulpower-linear"),
            rlenv.tasks.ComEquationPattern("#*@^#", "@^#", symmetrize = True, class_name = "mulpower-power"),
            rlenv.tasks.ComEquationPattern("#*@^#", "#*@^#", symmetrize = True, class_name = "mulpower-mulpower"),
            rlenv.tasks.ComEquationPattern("#+@^#", "#", symmetrize = True, class_name = "addpower-numeric"),
            rlenv.tasks.ComEquationPattern("#+@^#", "@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("#+@^#", "#+@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("#+@^#", "#*@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("#+@^#", "#+#*@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("#+@^#", "@^#", symmetrize = True, class_name = "addpower-power"),
            rlenv.tasks.ComEquationPattern("#+@^#", "#*@^#", symmetrize = True, class_name = "addpower-mulpower"),
            rlenv.tasks.ComEquationPattern("#+@^#", "#+@^#", symmetrize = True, class_name = "addpower-addpower"),
            rlenv.tasks.ComEquationPattern("@+@^#", "#", symmetrize = True, class_name = "addpower-numeric"),
            rlenv.tasks.ComEquationPattern("@+@^#", "@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("@+@^#", "#+@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("@+@^#", "#*@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("@+@^#", "#+#*@", symmetrize = True, class_name = "addpower-linear"),
            rlenv.tasks.ComEquationPattern("@+@^#", "@^#", symmetrize = True, class_name = "addpower-power"),
            rlenv.tasks.ComEquationPattern("@+@^#", "#*@^#", symmetrize = True, class_name = "addpower-mulpower"),
            rlenv.tasks.ComEquationPattern("@+@^#", "#+@^#", symmetrize = True, class_name = "addpower-addpower"),
            rlenv.tasks.ComEquationPattern("@+@^#", "@+@^#", symmetrize = True, class_name = "addpower-addpower")
        ]
    if seriesParams['test_step_evaluator_admit_unknown']:
        statePatterns.append(rlenv.tasks.UnknownStatePattern()) # default pattern, matches all
else:
    statePatterns = []

if seriesParams['test_equation_type'] == 'adversarial':
    # NOTE: if test_equation_type == "adversarial",
    #     will generate samples from the generator
    #     pertaining to each snapshot
    
    # prepare parameters
    adversarialParams = { key[12:] : value for key, value in seriesParams.items() if key.startswith("adversarial_") }
    # inherit in missing values from seriesParams
    for key, value in seriesParams.items():
        if not key.startswith("adversarial_") and (not key in adversarialParams or adversarialParams[key] is None):
            print(f"adversarial: inhert '{key}' from series params")
            adversarialParams[key] = value
else:
    # regular equation set for testing
    eqnGenerator = generate_equation_generator(seriesParams['test_equation_type'], 'x', seriesParams['equation_parameter'])

    # generate test tasks
    testTaskSet = [eqnGenerator.generate_sample() for k in range(args.num_test_tasks)]
    testTaskGenerator = rlenv.tasks.TaskGenerator(testTaskSet)
        
testTaskEvaluator = rlenv.tasks.EquationEvaluator(
        #supervisor = rlenv.supervised.LINEAR_SUPERVISOR,
        supervisor = rlenv.supervised.ComEquationSupervisor2("comlineq2"),
        class_patterns = statePatterns,
        generate_unknown_patterns = True,
        verbosity = 1
    )

testStepEvaluator = None
if args.test_step_evaluator is not None:
    if args.test_step_evaluator == "transition":
        testStepEvaluator = rlenv.tasks.TransitionStepEvaluator(
                state_patterns = statePatterns,
                state_pattern_formatter = __state_pattern_format,
                generate_unknown_patterns = True,
                abort_states = ["bad", "timeout"]
            )
    else:
        print("WARNING: Unknown test step evaluator '{args.test_step_evaluator}' will be ignored.")

# generate test id
testId = "test"
if args.test_evaluation_mode == "greedy":
    testId += "-greedy"
if args.test_equation_type.startswith('fixed_set:'):
    dataSetName = args.test_equation_type[args.test_equation_type.rfind('/') + 1 : args.test_equation_type.rfind('.')]
    testId += f"-{dataSetName}"
else:
    testId += f"-{args.equation_type}-N{args.num_test_tasks}"

# initialize statistics measures
successRate = []
successRateIllCond = []
successRateWellDef = []
successRateNumeric = []
successRateSymbolic = []
avgStepsSuccess = []
avgExcessSteps = []
avgReturnFrac = []
if args.record_task_states:
    taskStates = []
    taskClasses = []

# cycle epochs
startTime = datetime.datetime.now().replace(microsecond = 0)
for epochIndex, snapshotEpoch in enumerate(selectedEpochs):
    try:
        print(f"\rtesting, {100*epochIndex / len(selectedEpochs):.1f} %", end = '', flush = True)
        
        if seriesParams['test_equation_type'] == "adversarial":
            # create equation generator from snapshot of
            # adversarial platform
            
            # create environment
            adversarialEnv, adversarialNet = generate_equation_environment(adversarialParams, generator = True, identifier = '/generator/')
            
            # recover greediness schedule
            ADVERSARIAL_EPSILON_SCHEDULE = generate_greediness_schedule(adversarialParams)
                
            # import generator platform
            generatorFileName = f"{get_data_directory(seriesParams)}/gen.{baseId}-t{snapshotEpoch}.pt"
            eqnGenerator = rlenv.platforms.AdversarialTaskGeneratorPlatform.load_from_file(
                    file_name = generatorFileName,
                    environment = adversarialEnv,
                    network = adversarialNet,
                    task_generator = generate_solution_generator(solution_type = adversarialParams['solution_type'], variable = 'x', parameter = adversarialParams['equation_parameter']),
                    greediness_schedule = ADVERSARIAL_EPSILON_SCHEDULE,
                    load_replay_memory = False,
                    verbosity = args.verbosity
                )
            if args.test_evaluation_mode == "greedy":
                eqnGenerator.adap_greediness = None
                eqnGenerator.greediness_schedule = lambda t: adversarialParams['greediness_min']
            
            # generate test tasks
            testTaskSet = [eqnGenerator.generate_sample(training_mode = False) for k in range(args.num_test_tasks)]
            testTaskGenerator = rlenv.tasks.TaskGenerator(testTaskSet)
            
            if args.record_task_states:
                outFileBase = f"{dataDir}/{baseId}-t{snapshotEpoch}-{testId}"
                with open(f"{dataDir}/{baseId}-t{snapshotEpoch}-{testId}-tasks.txt", "w") as file:
                    for task in testTaskSet:
                        file.write(f"{task.get_LHS()} = {task.get_RHS()}\n")
                        
        # load snapshot (solver platform)
        fileName = f"{get_data_directory(seriesParams)}/{baseId}-t{snapshotEpoch}.pt"
        platform = rlenv.platforms.D2QPlatform.load_from_file(
                    file_name = fileName,
                    environment = environment,
                    network = onlineNet,
                    task_generator = eqnGenerator,
                    greediness_schedule = generate_greediness_schedule(seriesParams),
                    load_replay_memory = False,
                    verbosity = args.verbosity
                )
        
        if args.test_evaluation_mode == "greedy":
            platform.adap_greediness = None
            platform.greediness_schedule = lambda t: 0
        
        platform.total_return = 0
        
        # test
        if testTaskEvaluator is not None:
            testTaskEvaluator.reset()
        if testStepEvaluator is not None:
            testStepEvaluator.reset()
        testTaskGenerator.reset()
        try:
            with time_limit(args.test_time_limit):
                platform.test(args.num_test_tasks,
                              task_evaluator = testTaskEvaluator,
                              step_evaluator = testStepEvaluator,
                              task_generator = testTaskGenerator)
                if testTaskEvaluator is not None:
                    testStats = testTaskEvaluator.get_statistics()
                    successRate.append(testStats['success_rate'])
                    successRateIllCond.append(testStats['success_rate_illcond'])
                    successRateWellDef.append(testStats['success_rate_welldef'])
                    successRateNumeric.append(testStats['success_rate_numeric'])
                    successRateSymbolic.append(testStats['success_rate_symbolic'])
                    avgStepsSuccess.append(testStats['avg_steps_success'])
                    avgExcessSteps.append(testStats['avg_excess_steps'])
                    try:
                        avgReturnFrac.append(platform.total_return / testStats['ideal_return'])
                    except ZeroDivisionError:
                        avgReturnFrac.append(math.nan)
                        
                    if args.record_task_states:
                        states = np.zeros((args.num_test_tasks,), dtype = int)
                        states[testStats['success_ids']] = 1
                        taskStates.append(states)
                        
                        taskClasses.append(testStats['task_classes'])
                
                if testStepEvaluator is not None:
                    testStepEvaluator.export_statistics(
                            directory = dataDir,
                            file_name_root = f"{baseId}-t{snapshotEpoch}-{testId}"
                        )
        except TimeoutError:
            print(f"Test at epoch {snapshotEpoch} exceeded time limit.")
            successRate.append(math.nan)
            successRateIllCond.append(math.nan)
            successRateWellDef.append(math.nan)
            successRateNumeric.append(math.nan)
            successRateSymbolic.append(math.nan)
            avgStepsSuccess.append(math.nan)
            avgExcessSteps.append(math.nan)
            avgReturnFrac.append(math.nan)
    except Exception as exc:
        msg = f"""ERROR during test of machine
    {baseId}
Snapshot epoch: {snapshotEpoch}
Host: {node()}
Date: {datetime.datetime.now().replace(microsecond=0)}
----------------------------------------------------------
{traceback.format_exc()}
----------------------------------------------------------
total run time: {(datetime.datetime.now().replace(microsecond = 0) - startTime)}"""
        print(msg)
        
        if args.email_notification:
            email = f"""From: Crash Report <c7a587ep077@gmx.com>
To: {args.email_notification}
Subject: Error in test_equation ({args.machine_name} on {node()})

{msg}"""
            
            # Send the message via SMTP server.
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL('mail.gmx.com', 465, context = context) as server:
                server.ehlo()
                server.login('c7a587ep077@gmx.com', 'pJ096%.c291')
                server.sendmail('c7a587ep077@gmx.com', args.email_notification, email)
                print('Sent report to ' + args.email_notification)
        print("ABORTING TEST")
        sys.exit(0)

    # store results (every epoch)
    if testTaskEvaluator is not None:
        outFileName = f"{dataDir}/{baseId}-{testId}.dat"
        
        header = f"""version: 1
        equation_type: {args.equation_type}
        num_test_tasks: {args.num_test_tasks}
        reference_solver: comlineq2
        columns: epoch success_rate success_rate_ill success_rate_well success_rate_num success_rate_sym avg_steps avg_excess_steps avg_return_fraction
        """
        np.savetxt(
            outFileName,
            np.array([
                    selectedEpochs,
                    successRate,
                    successRateIllCond,
                    successRateWellDef,
                    successRateNumeric,
                    successRateSymbolic,
                    avgStepsSuccess,
                    avgExcessSteps,
                    avgReturnFrac
                ]).transpose(),
            header = header
        )
        print(f"Saved test results as '{outFileName}'.")
        
        if args.record_task_states:
            outFileBase = f"{dataDir}/{baseId}-{testId}"
            np.savetxt(
                f"{outFileBase}-task_states.dat",
                np.array(taskStates)
            )
            print(f"Saved test task states as '{outFileBase}-task_states.dat'.")
            
            np.savetxt(
                f"{outFileBase}-task_classes.dat",
                np.array(taskClasses)
            )
            print(f"Saved test task classes as '{outFileBase}-task_classes.dat'.")
            
            with open(f"{outFileBase}-task_class_labels.txt", "w") as file:
                for pattern in testTaskEvaluator.get_class_patterns():
                    file.write(f"{__state_pattern_format(pattern)}\n")
            print(f"Saved test task class labels as '{outFileBase}-task_class_labels.txt'.")
            
endTime = datetime.datetime.now().replace(microsecond = 0)
print("\r                                    \r")
print(f"finished test in {endTime - startTime}")
