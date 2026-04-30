#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 10 12:19:38 2022

@author: dabelow
"""

import math
import sys
import datetime
import argparse
import copy

import numpy as np
import matplotlib.pyplot as plt

import torch
import sympy

import rlenv
import rlenv.supervised
import isympy

import traceback
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import smtplib
import ssl
from platform import node

from dwutil.configuration import dict_from_file
from dwutil.conversion import list_from_str

from util_d2qn import generate_machine_id, \
                      generate_hidden_layer_code, \
                      generate_epsilon_schedule, \
                      generate_greediness_schedule
from util_equation import generate_equation_generator, \
                          generate_solution_generator, \
                          generate_equation_environment, \
                          generate_action_symbol_set, \
                          SUPPORTED_EQUATION_TYPES, \
                          get_action_from_code

parser = argparse.ArgumentParser()
parser.add_argument("--data_directory", default = None)
#parser.add_argument("-c", "--configure")
parser.add_argument("--equation_type", default = "axb-cint")
parser.add_argument("--equation_parameter", default = None)
parser.add_argument("--equation_force_cancel", dest = "equation_force_cancel", action = 'store_true')
parser.set_defaults(equation_force_cancel = False)
parser.add_argument("--term_size", type = int, default = 5)
parser.add_argument("--stack_size", type = int, default = 5)
parser.add_argument("--variable", default = "x")
parser.add_argument("--number_base", type = int, default = 2)
parser.add_argument("--number_scale", type = float, default = 100)
parser.add_argument("--number_complex", dest = 'number_complex', action = 'store_true')
parser.set_defaults(number_complex = False)
parser.add_argument("--number_relcap", type = float, default = 5)
parser.add_argument("--number_denominator_absmax", type = float, default = math.inf)
parser.add_argument("--number_strlenmax", type = float, default = math.inf)
parser.add_argument("--disable_rational_powers", dest = 'disable_rational_powers', action = 'store_true')
parser.set_defaults(disable_rational_powers = False)
parser.add_argument("--old_push_term_convention", dest = 'old_push_term_convention', action = 'store_true')
parser.set_defaults(old_push_term_convention = False)
parser.add_argument("--disable_pow_on_equation", dest = 'disable_pow_on_equation', action = 'store_true')
parser.set_defaults(disable_pow_on_equation = False)
parser.add_argument("--action_pow_on_equation", dest = 'action_pow_on_equation', action = 'store_true')
parser.set_defaults(action_pow_on_equation = False)

parser.add_argument("--replay_memory_size", type = int, default = 500000)
parser.add_argument("--min_replay_memory_size", type = int, default = 1000)
parser.add_argument("--replay_force_last_transitions", dest = 'replay_force_last_transitions', action = 'store_true')
parser.set_defaults(replay_force_last_transitions = False)
parser.add_argument("--experience_prioritization", default = False)
parser.add_argument("--experience_prioritization_alpha", type = float, default = 0.5)
parser.add_argument("--experience_prioritization_beta", default = '0.5')

parser.add_argument("--record_successful_episodes", type = int, default = 0)
parser.add_argument("--monitor_success_transitions", dest = "monitor_success_transitions", action = "store_true")
parser.set_defaults(monitor_success_transitions = False)
parser.add_argument("--monitor_singular_transitions", dest = "monitor_singular_transitions", action = "store_true")
parser.set_defaults(monitor_success_transitions = False)
parser.add_argument("--monitor_all_transitions", dest = "monitor_all_transitions", action = "store_true")
parser.set_defaults(monitor_all_transitions = False)
parser.add_argument("--transition_monitor_frequency", type = int, default = 1)
parser.add_argument("--transition_monitor_count", default = None)

parser.add_argument("--steps_per_epoch", type = int, default = 4)
parser.add_argument("--target_update_skip", type = int, default = 100)
parser.add_argument("--target_update_fraction", type = float, default = 1.0)
parser.add_argument("--double_q_learning", dest = 'double_q_learning', action = 'store_true')
parser.set_defaults(double_q_learning = False)

parser.add_argument("--discount_rate", type = float, default = 0.9)
parser.add_argument("--max_num_epochs", type = int, default = 100)
parser.add_argument("--greedy_action_sampling", dest = 'greedy_action_sampling', action = 'store_true')
parser.add_argument("--softmax_action_sampling", dest = 'greedy_action_sampling', action = 'store_false')
parser.set_defaults(greedy_action_sampling = True)
parser.add_argument("--greediness_schedule", default = None)
parser.add_argument("--greediness_scale", type = float, default = 10)
parser.add_argument("--greediness_min", type = float, default = 0.1)
parser.add_argument("--greediness_max", type = float, default = 1)
parser.add_argument('--mask_invalid_actions', dest='mask_invalid_actions', action='store_true')
parser.add_argument('--no-mask_invalid_actions', dest='mask_invalid_actions', action='store_false')
parser.set_defaults(mask_invalid_actions = True)

parser.add_argument('--loss_reduction', default = 'mean')
parser.add_argument('--wang_loss_extension', dest='wang_loss_extension', action='store_true')
parser.set_defaults(wang_loss_extension = False)

parser.add_argument("--network_hidden_dimensions", default = "8000,4000,2000")

parser.add_argument("--rewards", default = None)

parser.add_argument("--gradient_type", default = "sgd")
parser.add_argument("--learning_rate", default = '0.05')
parser.add_argument("--adap_learning_rate_min", type = float, default = 0.001)
parser.add_argument("--adap_learning_rate_max", type = float, default = 0.001)
parser.add_argument("--adap_learning_rate_exp", type = float, default = 1.0)
parser.add_argument("--batch_size", type = int, default = 128)
parser.add_argument("--momentum", type = float, default = 0)
parser.add_argument("--denominator_momentum", type = float, default = 0.99)
parser.add_argument("--denominator_min", type = float, default = 1.0e-8)
parser.add_argument("--adam_beta1", type = float, default = 0.9)
parser.add_argument("--adam_beta2", type = float, default = 0.999)
parser.add_argument("--weight_decay", type = float, default = 0)

parser.add_argument("--use_lookahead_tree", dest = 'use_lookahead_tree', action = 'store_true')
parser.set_defaults(use_lookahead_tree = False)
parser.add_argument("--lookahead_width", type = int, default = 0)
parser.add_argument("--lookahead_depth", type = int, default = 1)
parser.add_argument("--lookahead_frequency", type = float, default = 1.0)
parser.add_argument("--lookahead_collapse_threshold", type = float, default = 0.0)

parser.add_argument("--singular_actions", default = None)
parser.add_argument("--singular_action_test_rate", type = float, default = 1.0)

parser.add_argument("--shuffle_terms", dest = 'shuffle_terms', action = 'store_true')
parser.set_defaults(shuffle_terms = False)

parser.add_argument("--supervisor", default = None)
parser.add_argument("--supervisor_share", type = float, default = 1)

parser.add_argument("--equation_domain_measure", default = None)
parser.add_argument("--equation_complexity_measure", default = None)
parser.add_argument("--equation_finished_measure", default = None)
parser.add_argument("--equation_max_branches", type = float, default = math.inf)

parser.add_argument("--machine_name", default = "test")
parser.add_argument("--starting_epoch", default = None)
parser.add_argument("--training_episodes", type = int, default = 50)
parser.add_argument("--epochs_per_episode", type = int, default = 200000)

parser.add_argument("--verbosity", type = int, default = 1)
parser.add_argument("--processing_timeout", type = int, default = 10)

parser.add_argument("--num_threads", type = int, default = 1)

parser.add_argument("--initial_machine_id", default = None)

parser.add_argument("--old_equation_type", default = None)
parser.add_argument("--old_term_size", type = int, default = -1)
parser.add_argument("--old_actions", default = None)
parser.add_argument("--old_rewards", default = None)
parser.add_argument("--old_variable", default = None)
parser.add_argument("--old_stack_size", type = int, default = -1)
parser.add_argument("--old_number_code", type = int, default = -1)
parser.add_argument("--old_number_base", type = int, default = -1)
parser.add_argument("--old_number_scale", type = float, default = -1)
parser.add_argument("--old_number_complex", default = None)
parser.add_argument("--old_number_relcap", type = float, default = -1)
parser.add_argument("--old_shuffle_terms", default = None)

parser.add_argument("--old_symbols_parentheses_first", dest = 'old_symbols_parentheses_first', action = 'store_true')
parser.set_defaults(old_symbols_parentheses_first = False)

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

GLOBCFG = dict_from_file('global_settings.cfg',
                         defaults = {
                                 'show_plots': False
                             })
if args.data_directory is not None:
    GLOBCFG['data_directory'] = args.data_directory

print(f"show plots? {GLOBCFG['show_plots']}")
print(f"CUDA devices: {torch.cuda.device_count()}")

# ad-hoc args
#args.machine_name = "testexplorer"
#args.sv_machine_name = "supervisor"
#args.supervisor = 'network:1'
#args.use_lookahead_tree = True
#args.lookahead_width = 4
#args.lookahead_depth = 4
#args.lookahead_collapse_threshold = 0.1
#args.singular_actions = "R^"
#args.verbosity = 4
#args.record_successful_episodes = 10
#args.monitor_success_transitions = True
#args.monitor_singular_transitions = True
#args.monitor_all_transitions = True
#args.transition_monitor_frequency = 0
#args.network_hidden_dimensions = "4000,2000,1000"
#args.term_size = 11
#args.wang_loss_extension = True
#args.loss_reduction = 'none'
#args.supervisor = "comlineq2"
#args.supervisor_share = 1
#args.equation_type = "adversarial"
#args.equation_type = "fixed_set:./testeqns.txt"
#args.equation_type = "scquad-ccpxint"
#args.equation_parameter = 'c'
#args.shuffle_terms = True
#args.starting_epoch = 199001
#args.initial_machine_id = 'fixer1-TS5-SS5-LD4000D2000D1000-d2qn-f32-m_ia-M100000-TUS100-_g0.9-sgd-_h0.02-B512-_e+exp,20,0.1'
#args.initial_machine_id = 'test/test-target-t9099001'
#args.training_episodes = 5
#args.epochs_per_episode = 10000
#args.learning_rate = 0.02
#args.learning_rate = "adaptive:success"
#args.adap_learning_rate_min = 0.005
#args.adap_learning_rate_max = 0.05
#args.adap_learning_rate_exp = 0.5
#args.mask_invalid_actions = True
#args.greedy_action_sampling = False
#args.greediness_schedule = 'adaptive:success'
#args.greediness_scale = 20
#args.greediness_max = 0.5
#args.replay_memory_size = 10000
#args.min_replay_memory_size = 128
#args.replay_force_last_transitions = True
#args.experience_prioritization = "proportional"
#args.experience_prioritization_alpha = 0.7
#args.experience_prioritization_beta = 'exp,1000000,1,0.5'
#args.target_update_skip = 100
#args.target_update_fraction = 0.1
#args.double_q_learning = True
#args.batch_size = 32
#args.rewards = "./rew-c3-sp1-ap0.25-ia-1-adv+c3-f0-s-0.2"
#args.gradient_type = 'adam'
#args.denominator_momentum = 0.95
#args.denominator_min = 0.01
#args.adam_beta1 = 0.8
#args.adam_beta2 = 0.95
#args.number_base = 3
#args.number_complex = True
#args.number_strlenmax = 100
#args.stack_size = 5
#args.equation_complexity_measure = "pow?"
#args.equation_domain_measure = "algebraic?"
#args.equation_finished_measure = "complexity<=0"
#args.adversarial_action_push_random = True

#args.old_number_base = 2
#args.old_stack_size = 5

# NUMBER_CODE = rlenv.envs.NUMBER_CODE_POSITION | rlenv.envs.NUMBER_CODE_VALUE

MACHINE_NAME = args.machine_name
if args.starting_epoch is None:
    SNAPSHOT_TIME = None
else:
    SNAPSHOT_TIME = int(args.starting_epoch)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# define global parameter settings
#TERM_SIZE_EQN = args.term_size
#STACK_SIZE = 5
#VARIABLE_SYMBOL = 'x'
#NUMBER_BASE = 2
#NUMBER_SCALE = 1000
#NUMBER_RELCAP = 10

MACHINE_NAME += f"-TS{args.term_size}"
MACHINE_NAME += f"-SS{args.stack_size}"
if args.shuffle_terms:
    MACHINE_NAME += '-st'

#REPLAY_MEMORY_SIZE = 10000
#MIN_REPLAY_MEMORY_SIZE = 1000
#TARGET_UPDATE_SKIP = 10
#DISCOUNT_RATE = 0.9
#MAX_NUM_EPOCHS = 100

#def EPSILON_SCHEDULE(t):
#    #return args.greediness_min
#    return (args.greediness_max - args.greediness_min) * math.exp(-t / (args.greediness_scale * args.replay_memory_size)) + args.greediness_min

#if args.greediness_schedule is None:
#    GREEDINESS_SCHEDULE_ID = f"_e+exp,{args.greediness_scale},{args.greediness_min}"
#    if args.greediness_max < 1:
#        GREEDINESS_SCHEDULE_ID += f",{args.greediness_max}"
#elif args.greediness_schedule == 'none':
#    GREEDINESS_SCHEDULE_ID = None
#else:
#    GREEDINESS_SCHEDULE_ID = args.greediness_schedule

if not args.learning_rate.startswith('adaptive:'):
    args.learning_rate = float(args.learning_rate)
if args.adversarial_learning_rate and not args.adversarial_learning_rate.startswith('adaptive'):
    args.adversarial_learning_rate = float(args.adversarial_learning_rate)

if args.supervisor is None:
    SUPERVISION_SCHEDULE = None
else:
    if args.supervisor == "comlineq":
        args.supervisor = rlenv.supervised.LINEAR_SUPERVISOR
    elif args.supervisor == "comlineq2":
        args.supervisor = rlenv.supervised.ComEquationSupervisor2("comlineq2")
    elif args.supervisor == 'network':
        seriesParams = vars(args)
        svParams = copy.copy(seriesParams)
        for key, value in seriesParams.items():
            if key.startswith('sv_'):
                if value is not None:
                    orgKey = key[3:]
                    svParams[orgKey] = type(seriesParams[orgKey])(value)
        # if args.sv_equation_type is None:
        #     svParams['equation_type'] = args.equation_type
        # else:
        #     svParams['equation_type'] = args.sv_equation_type
        # if args.sv_number_base is None:
        #     svParams['number_base'] = args.number_base
        # else:
        #     svParams['number_base'] = 
        # if args.sv_number_complex is None:
        #     svParams['number_complex'] = args.number_complex
        # else:
        #     svParams['number_complex'] = bool(args.sv_number_complex)
        # if args.sv_disable_rational_powers is None:
        #     svParams['disable_rational_powers'] = args.disable_rational_powers
        # else:
        #     svParams['disable_rational_powers'] = bool(args.sv_disable_rational_powers)
        
        svParams['layer_code'] = generate_hidden_layer_code(svParams['network_hidden_dimensions'])
        svParams['greediness_schedule'] = rlenv.util.Schedule.create_from_specs(*svParams['greediness_schedule'].split(','))
        
        # create supervisor environment
        svEnvironment, svNetwork = generate_equation_environment(svParams, identifier = "/supervisor/")
        
        # load network parameters
        svId = f"{generate_machine_id(svParams)}-t{svParams['sv_epoch']}"
        svFileName = f"{GLOBCFG['data_directory']}/{svId}.onw.pt"
        svNetwork = torch.load(
                svFileName,
                map_location = DEVICE
            )
        print(f"imported supervisor network from file '{svFileName}'")
        
        # generate network supervisor
        args.supervisor = rlenv.supervised.D2QNSupervisor(
                environment = svEnvironment,
                network = svNetwork,
                device = DEVICE
            )
    else:
        print(f"Unknown supervisor '{args.supervisor}'.")
        sys.exit(0)
    SUPERVISION_SCHEDULE = rlenv.util.Schedule(name = f"const,{args.supervisor_share}",
                                    func = lambda t: args.supervisor_share)

#LEARNING_RATE = 0.005
#BATCH_SIZE = 100

args.network_hidden_dimensions = list_from_str(args.network_hidden_dimensions, type = int)
#NETWORK_HIDDEN_DIMENSIONS = [
#        ('P', 2, 0, 1),
#        ('C2', 32, 3),
#        ('C2', 32, 3),
#        ('C2', 32, 1),
#        4000,
#        1000
#    ]
NETWORK_CODE = generate_hidden_layer_code(args.network_hidden_dimensions)

seriesParams = vars(args)
actions, symbols = generate_action_symbol_set(seriesParams)

if args.rewards is None:
    seriesParams['rewards'] = {
            'complete': 3,
            'invalid-action': -1,
            'numerical-overflow': 0,
            'stack-overflow': -0.25,
            'stack-penalty': 1,
            'assumptions-penalty': 0.25
        }
else:
    seriesParams['rewards'] = dict_from_file(args.rewards)

EPSILON_SCHEDULE = generate_greediness_schedule(seriesParams)

seriesParams['number_code'] = rlenv.envs.NUMBER_CODE_POSITION | rlenv.envs.NUMBER_CODE_VALUE
if not 'number_absmax' in seriesParams:
    seriesParams['number_absmax'] = seriesParams['number_relcap']

# environment = rlenv.envs.EquationEnvironment(
#         term_size = args.term_size,
#         eqn = eqnGenerator.generate_sample(),
#         actions = actions,
#         symbols = symbols,
#         rewards = REWARDS,
#         variable = args.variable,
#         stack_size = args.stack_size,
#         number_code = NUMBER_CODE,
#         number_base = args.number_base,
#         number_scale = args.number_scale,
#         number_complex = args.number_complex,
#         number_absmax = args.number_relcap,
#         check_is_constant = CHECK_IS_CONSTANT,
#         shuffle_terms = args.shuffle_terms,
#         equation_force_cancel = args.equation_force_cancel,
#         processing_timeout = 10
#     )
environment, onlineNet = generate_equation_environment(seriesParams, identifier = '/solver/')
print("network dimensions:")
print(f"    input: {np.array(environment.get_state_dimensions()).prod()}")
print(f"    output: {environment.get_num_action_codes()}")

if args.equation_type == "adversarial":
    adversarialParams = { key[12:] : value for key, value in seriesParams.items() if key.startswith("adversarial_") }
    # inherit in missing values from seriesParams
    for key, value in seriesParams.items():
        if not key.startswith("adversarial_") and (not key in adversarialParams or adversarialParams[key] is None):
            print(f"adversarial: inhert '{key}' from series params")
            adversarialParams[key] = value


# if args.equation_parameter is None:
#     CHECK_IS_CONSTANT = None
# else:
#     CHECK_IS_CONSTANT = lambda symbol: symbol.startswith(args.equation_parameter)


# onlineNet = rlenv.networks.D2QNetwork(
#         input_dimension = environment.get_state_dimensions(),
#         hidden_layers = NETWORK_HIDDEN_DIMENSIONS,
#         output_dimension = environment.get_num_action_codes(),
#         dtype = environment.dtype
#     )

if args.singular_actions is None:
    args.singular_actions = []
else:
    actionCodes = list_from_str(args.singular_actions, sep = ",")
    args.singular_actions = []
    for code in actionCodes:
        args.singular_actions.append(get_action_from_code(code))
print(f"singular actions: {args.singular_actions}")

if SNAPSHOT_TIME is None or SNAPSHOT_TIME < 0:
    if args.initial_machine_id is not None:
        # adopt weights from another network
        
        # check specifications of old environment
        oldParams = { key[4:] : value for key, value in seriesParams.items() if key.startswith("old_") }
        for key, value in seriesParams.items():
            if not key.startswith("old_") and (not key in oldParams or oldParams[key] is None):
                oldParams[key] = value
        # if args.old_equation_type is None:
        #     args.old_equation_type = args.equation_type
        
        # if args.old_term_size < 0:
        #     args.old_term_size = args.term_size
            
        # if args.old_rewards is None:
        #     args.old_rewards = seriesParams['rewards']
        # else:
        #     args.old_rewards = dict_from_file(args.old_rewards)
            
        # if args.old_variable is None:
        #     args.old_variable = args.variable
        # if args.old_stack_size < 0:
        #     args.old_stack_size = args.stack_size
        # if args.old_number_code < 0:
        #     args.old_number_code = seriesParams['number_code']
        # if args.old_number_base < 0:
        #     args.old_number_base = args.number_base
        # if args.old_number_scale < 0:
        #     args.old_number_scale = args.number_scale
        # if args.old_number_relcap < 0:
        #     args.old_number_relcap = args.number_relcap
        
        # if args.old_number_complex is None:
        #     args.old_number_complex = args.number_complex
        # else:
        #     args.old_number_complex = bool(args.old_number_complex)
        
        # if args.old_shuffle_terms is None:
        #     args.old_shuffle_terms = args.shuffle_terms
        # else:
        #     args.old_shuffle_terms = bool(args.old_shuffle_terms)
        
        if args.old_actions is None:
            old_actions, old_symbols = generate_action_symbol_set(oldParams)
        else:
            old_actions = args.old_actions
            old_symbols = isympy.comterm.SYMBOLS
        
        oldEnvironment, predecessorNetwork = generate_equation_environment(seriesParams, identifier = '/old_solver/')
        # oldEnvironment = rlenv.envs.EquationEnvironment(
        #         term_size = args.old_term_size,
        #         eqn = isympy.eqns.ComEquation.from_string('x=1'),
        #         actions = old_actions,
        #         symbols = old_symbols,
        #         rewards = args.old_rewards,
        #         variable = args.old_variable,
        #         stack_size = args.old_stack_size,
        #         number_code = args.old_number_code,
        #         number_scale = args.old_number_scale,
        #         number_complex = args.old_number_complex,
        #         number_absmax = args.old_number_relcap,
        #         shuffle_terms = args.old_shuffle_terms,
        #         check_is_constant = environment.check_is_constant
        #     )
        in_old_from_new, out_old_from_new = environment.get_io_translator(oldEnvironment)
        
        # load old network
        predecessorFileName = f"{GLOBCFG['data_directory']}/{args.initial_machine_id}.onw.pt"
        predecessorNetwork = torch.load(predecessorFileName,
                                        map_location = DEVICE)
        print(f"imported predecessor network from file '{predecessorFileName}'")
        
        onlineNet.adopt(predecessorNetwork,
                        relative_extension_weight = 0,
                        old_in_index = in_old_from_new,
                        old_out_index = out_old_from_new)
        print("adopted predecessor weights in new online network")
    
    # create equation generator
    if args.equation_type == "adversarial":
        # adversarial generator: set up environment
        adversarialEnv, adversarialNet = generate_equation_environment(adversarialParams, generator = True, identifier = '/generator/')
        
        # adversarial generator: set up learning platform
        ADVERSARIAL_EPSILON_SCHEDULE = generate_greediness_schedule(adversarialParams)
        
        eqnGenerator = rlenv.platforms.AdversarialTaskGeneratorPlatform(
                environment = adversarialEnv,
                network = adversarialNet,
                task_generator = generate_solution_generator(solution_type = adversarialParams['solution_type'], variable = 'x', parameter = adversarialParams['equation_parameter']),
                loss_function = torch.nn.MSELoss(reduction = args.loss_reduction),
                discount_rate = adversarialParams['discount_rate'],
                replay_memory_size = adversarialParams['replay_memory_size'],
                min_replay_memory_size = adversarialParams['replay_memory_size'],
                steps_per_epoch = adversarialParams['steps_per_epoch'],
                target_update_skip = adversarialParams['target_update_skip'],
                target_update_fraction = adversarialParams['target_update_fraction'],
                use_double_q_learning = adversarialParams['double_q_learning'],
                max_num_epochs = adversarialParams['max_num_epochs'],
                batch_size = adversarialParams['batch_size'],
                gradient_type = adversarialParams['gradient_type'],
                learning_rate = adversarialParams['learning_rate'],
                adap_learning_rate_min = adversarialParams['adap_learning_rate_min'],
                adap_learning_rate_max = adversarialParams['adap_learning_rate_max'],
                adap_learning_rate_exp = adversarialParams['adap_learning_rate_exp'],
                greedy_action_sampling = adversarialParams['greedy_action_sampling'],
                greediness_schedule = ADVERSARIAL_EPSILON_SCHEDULE,
                adap_greediness_min = adversarialParams['greediness_min'],
                adap_greediness_max = adversarialParams['greediness_max'],
                adap_greediness_exp = adversarialParams['greediness_scale'],
                mask_invalid_actions = args.mask_invalid_actions,
                device = DEVICE,
                num_cpu_threads = args.num_threads,
                verbosity = args.verbosity
            )
    else:
        eqnGenerator = generate_equation_generator(
                equation_type = args.equation_type,
                variable = args.variable,
                parameter = args.equation_parameter
            )
    
    platform = rlenv.platforms.D2QPlatform(
            environment = environment,
            network = onlineNet,
            task_generator = eqnGenerator,
            loss_function = torch.nn.MSELoss(reduction = args.loss_reduction),
            use_wang_loss_extension = args.wang_loss_extension,
            discount_rate = args.discount_rate,
            replay_memory_size = args.replay_memory_size,
            min_replay_memory_size = args.min_replay_memory_size,
            replay_force_last_transitions = args.replay_force_last_transitions,
            use_experience_prioritization = args.experience_prioritization,
            experience_prioritization_alpha = args.experience_prioritization_alpha,
            experience_prioritization_beta = rlenv.util.Schedule.create_from_specs(*args.experience_prioritization_beta.split(",")),
            steps_per_epoch = args.steps_per_epoch,
            target_update_skip = args.target_update_skip,
            target_update_fraction = args.target_update_fraction,
            use_double_q_learning = args.double_q_learning,
            max_num_epochs = args.max_num_epochs,
            batch_size = args.batch_size,
            gradient_type = args.gradient_type,
            learning_rate = args.learning_rate,
            adap_learning_rate_min = args.adap_learning_rate_min,
            adap_learning_rate_max = args.adap_learning_rate_max,
            adap_learning_rate_exp = args.adap_learning_rate_exp,
            gradient_momentum = args.momentum,
            gradient_denominator_momentum = args.denominator_momentum,
            gradient_denominator_min = args.denominator_min,
            gradient_adam_betas = (args.adam_beta1, args.adam_beta2),
            weight_decay = args.weight_decay,
            greedy_action_sampling = args.greedy_action_sampling,
            greediness_schedule = EPSILON_SCHEDULE,
            adap_greediness_min = args.greediness_min,
            adap_greediness_max = args.greediness_max,
            adap_greediness_exp = args.greediness_scale,
            supervisor = args.supervisor,
            supervisor_share_schedule = SUPERVISION_SCHEDULE,
            mask_invalid_actions = args.mask_invalid_actions,
            use_lookahead_tree = args.use_lookahead_tree,
            lookahead_width = args.lookahead_width,
            lookahead_depth = args.lookahead_depth,
            lookahead_frequency = args.lookahead_frequency,
            lookahead_collapse_threshold = args.lookahead_collapse_threshold,
            singular_actions = args.singular_actions,
            singular_action_test_rate = args.singular_action_test_rate,
            record_successful_episodes = args.record_successful_episodes,
            monitor_success_transitions = args.monitor_success_transitions,
            monitor_singular_transitions = args.monitor_singular_transitions,
            monitor_all_transitions = args.monitor_all_transitions,
            transition_monitor_frequency = args.transition_monitor_frequency,
            transition_monitor_count = args.transition_monitor_count,
            device = DEVICE,
            verbosity = args.verbosity,
            num_cpu_threads = args.num_threads
        )
    
    fileName = f"{GLOBCFG['data_directory']}/{MACHINE_NAME}-{NETWORK_CODE}-{platform.generate_id()}.pt"
    platform.save_to_file(fileName)
    print(f"Saved initial solver configuration as '{fileName}'.")
    
    if args.equation_type == "adversarial":
        generatorFileName = f"{GLOBCFG['data_directory']}/gen.{MACHINE_NAME}-{NETWORK_CODE}-{platform.generate_id()}.pt"
        platform.task_generator.save_to_file(generatorFileName)
        print(f"Saved initial generator configuration as '{generatorFileName}'.")
else:
    idStr = "d2qn"
    idStr += "-f32" # if dtype is torch.float32
    if args.mask_invalid_actions:
        idStr += "-m_ia"
    idStr += f"-M{args.replay_memory_size}"
    if args.replay_force_last_transitions:
        idStr += "+last"
    if args.monitor_all_transitions:
        idStr += f"+mon{args.transition_monitor_frequency}"
        if args.transition_monitor_count and args.transition_monitor_count != args.replay_memoy_size:
            idStr += f",{args.transition_monitor_count}"
    if args.experience_prioritization:
        idStr += "-XP"
        if args.experience_prioritization == "proportional":
            idStr += "+st"
        idStr += f"+_a{args.experience_prioritization_alpha}+_b{args.experience_prioritization_beta}"
    if args.steps_per_epoch > 1:
        idStr += f"-p{args.steps_per_epoch}"
    idStr += f"-TUS{args.target_update_skip}"
    if args.target_update_fraction < 1:
        idStr += f"-TUF{args.target_update_fraction}"
    if args.double_q_learning:
        idStr += "-2Q"
    idStr += f"-_g{args.discount_rate}"
    if args.loss_reduction != 'mean':
        idStr += f"-LMSE+{args.loss_reduction}"
    if args.wang_loss_extension:
        idStr += "-Wlx"
    idStr += f"-{args.gradient_type}"
    if args.learning_rate == 'adaptive:success':
        idStr += f"-_hA+c{args.adap_learning_rate_min},{args.adap_learning_rate_max},{args.adap_learning_rate_exp}"
    else:
        idStr += f"-_h{args.learning_rate}"
    idStr += f"-B{args.batch_size}"
    if args.momentum > 0:
        idStr += f"-_m{args.momentum}"
    if args.gradient_type == 'rmsprop' and args.denominator_momentum > 0:
        idStr += f"-_a{args.denominator_momentum}"
    if args.gradient_type == 'rmsprop' and args.denominator_min > 0:
        idStr += f"-_e{args.denominator_min}"
    if args.gradient_type == 'adam':
        idStr += f"-_b{args.adam_beta1},{args.adam_beta2}"
        
    if args.greediness_schedule == 'adaptive:success':
        idStr += f"-_eA+c{args.greediness_min},{args.greediness_max},{args.greediness_scale}"
    elif isinstance(EPSILON_SCHEDULE, rlenv.util.Schedule):
        idStr += f"-_e+{EPSILON_SCHEDULE}"
    
    if args.supervisor is not None:
        idStr += f"-SV{SUPERVISION_SCHEDULE}"
    
    if args.use_lookahead_tree:
        idStr += f"-LAT+w{args.lookahead_width}+d{args.lookahead_depth}"
        if args.lookahead_frequency < 1:
            idStr += f"+f{args.lookahead_frequency}"
        if args.lookahead_collapse_threshold > 0:
            idStr += f"+c{args.lookahead_collapse_threshold}"
        
    
    if args.initial_machine_id is not None:
        fullId = args.initial_machine_id
    else:
        fullId = f"{MACHINE_NAME}-{NETWORK_CODE}-{idStr}"
    
    # create equation generator
    if args.equation_type == "adversarial":
        # adversarial generator: set up environment
        adversarialEnv, adversarialNet = generate_equation_environment(adversarialParams, generator = True, identifier = '/generator/')
        
        # adversarial generator: import
        ADVERSARIAL_EPSILON_SCHEDULE = generate_greediness_schedule(adversarialParams)
        
            
        generatorFileName = f"{GLOBCFG['data_directory']}/gen.{fullId}-t{SNAPSHOT_TIME}.pt"
        eqnGenerator = rlenv.platforms.AdversarialTaskGeneratorPlatform.load_from_file(
                file_name = generatorFileName,
                environment = adversarialEnv,
                network = adversarialNet,
                task_generator = generate_solution_generator(solution_type = adversarialParams['solution_type'], variable = 'x', parameter = adversarialParams['equation_parameter']),
                greediness_schedule = ADVERSARIAL_EPSILON_SCHEDULE,
                verbosity = args.verbosity,
                num_cpu_threads = args.num_threads
            )
        print(f"Loaded generator platform from file '{generatorFileName}'.")
    else:
        eqnGenerator = generate_equation_generator(
                equation_type = args.equation_type,
                variable = args.variable,
                parameter = args.equation_parameter
            )
    
    # import solver platform
    fileName = f"{GLOBCFG['data_directory']}/{fullId}-t{SNAPSHOT_TIME}.pt"
    platform = rlenv.platforms.D2QPlatform.load_from_file(
            file_name = fileName,
            environment = environment,
            network = onlineNet,
            task_generator = eqnGenerator,
            greediness_schedule = EPSILON_SCHEDULE,
            supervisor = args.supervisor,
            supervisor_share_schedule = SUPERVISION_SCHEDULE,
            verbosity = args.verbosity,
            num_cpu_threads = args.num_threads
        )
    print(f"Loaded solver platform from file '{fileName}'.")
#sys.exit(0)    

print(f"ALPHABET: {environment.symbols}")

print("ACTION TABLE:")
for actionIndex, action in enumerate(actions):
    print(f"    [{actionIndex:3}] {action}")
    
print("REWARDS:")
for name, value in environment.rewards.items():
    print(f"    {name}: {value}")

#print("network:")
#for k, param in enumerate(platform.online_network.parameters()):
#    print(f"[{k:3}] shape {param.shape} {param}")
#
#sys.exit(0)

NUM_TRAINING_EPISODES = args.training_episodes
NUM_EPOCHS_PER_EPISODE = args.epochs_per_episode
trainingEpochs = [0]
totalReturn = [0]
totalTrainingLoss = [0]
actionStats = [np.zeros(environment.get_num_action_codes(),)]

platformID = f"{platform.generate_id(incl_time = False)}"
print(f"platform ID: {platformID}")

#input("Press ENTER to start training ...")

startTime = datetime.datetime.now().replace(microsecond = 0)

for k in range(NUM_TRAINING_EPISODES):
    try:
        status = platform.train(NUM_EPOCHS_PER_EPISODE)
        trainingEpochs.append(platform.training_epoch_count)
        totalReturn.append(platform.total_return)
        totalTrainingLoss.append(platform.training_acc_loss)
        actionStats.append(platform.action_counts / platform.action_counts.sum())
        
        # save snapshot
        fileName = f"{GLOBCFG['data_directory']}/{MACHINE_NAME}-{NETWORK_CODE}-{platform.generate_id()}.pt"
        platform.save_to_file(fileName)
        print(f"Saved solver snapshot as '{fileName}'.")
    
        if args.equation_type == "adversarial":
            generatorFileName = f"{GLOBCFG['data_directory']}/gen.{MACHINE_NAME}-{NETWORK_CODE}-{platform.generate_id()}.pt"
            platform.task_generator.save_to_file(generatorFileName)
            print(f"Saved generator snapshot as '{generatorFileName}'.")
    
        if status < 0:
            print(f"An error occured in training episode {k+1}. Aborting training.")
            break
        # # re-import test
        # reimportEnvironment = rlenv.envs.EquationEnvironment(
        #         term_size = args.term_size,
        #         eqn = eqnGenerator.generate_sample(),
        #         actions = actions,
        #         rewards = REWARDS,
        #         variable = args.variable,
        #         stack_size = args.stack_size,
        #         number_code = NUMBER_CODE,
        #         number_base = args.number_base,
        #         number_scale = args.number_scale,
        #         number_absmax = args.number_relcap,
        #         processing_timeout = 10
        #     )
        # reimportOnlineNet = rlenv.networks.D2QNetwork(
        #         env = reimportEnvironment,
        #         hidden_dimensions = NETWORK_HIDDEN_DIMENSIONS
        #     )
        # reimportPlatform =  rlenv.platforms.D2QPlatform.load_from_file(
        #         file_name = fileName,
        #         environment = reimportEnvironment,
        #         network = reimportOnlineNet,
        #         task_generator = eqnGenerator,
        #         greediness_schedule = EPSILON_SCHEDULE,
        #         verbosity = args.verbosity
        #     )
        # orgParam = onlineNet.parameters()
        # reiParam = reimportOnlineNet.parameters()
        # for k, (org, rei) in enumerate(zip(orgParam, reiParam)):
        #     if org == rei:
        #         print(f" [{k}] equal")
        #     else:
        #         print(f" [{k}] org: {org}")
        #         print(f" [{k}] rei: {rei}")
        #     input("Press ENTER to continue")
        # for attr in dir(reimportPlatform):
        #     if attr.startswith('__') and attr.endswith('__'):
        #         continue
        #     print(f"Attribute '{attr}':")
        #     org = getattr(platform, attr)
        #     rei = getattr(reimportPlatform, attr)
        #     try:
        #         if org == rei:
        #             print("    equal")
        #         else:
        #             print(f"    org: {org}")
        #             print(f"    rei: {rei}")
        #     except:
        #         print(f"    org: {org}")
        #         print(f"    rei: {rei}")
        #     input("Press ENTER to continue")
        #sys.exit(0)
    except Exception as exc:
        msg = f"""ERROR during training of machine
    {MACHINE_NAME}-{NETWORK_CODE}-{platform.generate_id()}
Episode: {k}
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
Subject: Error in train_equation ({MACHINE_NAME} on {node()})

{msg}"""
            
            # Send the message via SMTP server.
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL('mail.gmx.com', 465, context = context) as server:
                server.ehlo()
                server.login('c7a587ep077@gmx.com', 'pJ096%.c291')
                server.sendmail('c7a587ep077@gmx.com', args.email_notification, email)
                print('Sent report to ' + args.email_notification)
        print("ABORTING TRAINING")
        sys.exit(0)
endTime = datetime.datetime.now().replace(microsecond = 0)
print(f"Finished training in {(endTime - startTime)}")
    

print(f"solved equations: {platform.solved_tasks_count} (out of {platform.episode_count})")

actionStats = np.array(actionStats)
print(f"action stats: {actionStats.shape}")


if GLOBCFG['show_plots']:    
    plt.plot(trainingEpochs, totalReturn)
    plt.plot(trainingEpochs, totalTrainingLoss)
    plt.show()
    
    for a in range(environment.get_num_action_codes()):
        plt.plot(trainingEpochs, actionStats[:, a])
