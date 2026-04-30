#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 13 10:56:23 2022

@author: dabelow
"""

import re
import glob
import os

import torch

import rlenv
from rlenv.util import Schedule

from dwutil.conversion import list_from_str, minstr
from dwutil.configuration import dict_from_file

GLOBCFG = dict_from_file('global_settings.cfg',
                         defaults = {
                                 'show_plots': False
                             })

def generate_machine_id(params):
    if 'hard_id' in params:
        idStr = params['hard_id']
    else:
        idStr = params['machine_name']
        if 'term_size' in params:
            idStr += f"-TS{params['term_size']}"
        if 'stack_size' in params:
            idStr += f"-SS{params['stack_size']}"
        if 'shuffle_terms' in params and params['shuffle_terms']:
            idStr += '-st'
        
        if 'layer_code' in params:
            idStr += f"-{params['layer_code']}"
        if 'network_type' in params:
            idStr += f"-{params['network_type']}"
        if 'data_type' in params:
            if params['data_type'] == torch.float32:
                idStr += "-f32"
        if 'mask_invalid_actions' in params and params['mask_invalid_actions']:
            idStr += "-m_ia"
        if 'replay_memory_capacity' in params:
            idStr += f"-M{params['replay_memory_capacity']}"
        if 'monitor_all_transitions' in params and params['monitor_all_transitions']:
            idStr += f"+mon{params['transition_monitor_frequency']}"
            if 'transition_monitor_count' in params and params['transition_monitor_count'] and params['transition_monitor_count'] != params['replay_memory_capacity']:
                idStr += f",{params['transition_monitor_count']}"
        if 'replay_force_last_transitions' in params and params['replay_force_last_transitions']:
            idStr += "+last"
        if 'use_experience_prioritization' in params and params['use_experience_prioritization']:
            idStr += "-XP"
            if params['use_experience_prioritization'] == "proportional":
                idStr += "+st"
            idStr += f"+_a{params['experience_prioritization_alpha'] if 'experience_prioritization_alpha' in params else 0.5}+_b{params['experience_prioritization_beta'] if 'experience_prioritization_beta' in params else 0.5}"
        if 'steps_per_epoch' in params and params['steps_per_epoch'] > 1:
            idStr += f"-p{params['steps_per_epoch']}"
        if 'target_update_skip' in params:
            idStr += f"-TUS{params['target_update_skip']}"
        if 'target_update_fraction' in params and params['target_update_fraction'] < 1:
            idStr += f"-TUF{params['target_update_fraction']}"
        if 'use_double_q_learning' in params and params['use_double_q_learning']:
            idStr += "-2Q"
        if 'discount_rate' in params:
            idStr += f"-_g{params['discount_rate']}"
        if 'loss_function' in params and params['loss_function'] != "MSE+mean":
            idStr += f"-L{params['loss_function']}"
        if 'use_wang_loss_extension' in params and params['use_wang_loss_extension']:
            idStr += "-Wlx"
        if 'gradient_type' in params:
            idStr += f"-{params['gradient_type']}"
        if 'learning_rate' in params:
            if isinstance(params['learning_rate'], str) and params['learning_rate'].startswith('adaptive:'):
                idStr += "-_hA"
                if params['learning_rate'] == 'adaptive:success':
                    idStr += f"+c{params['adap_learning_rate_min']},{params['adap_learning_rate_max']},{params['adap_learning_rate_exp']}"
            else:
                idStr += f"-_h{params['learning_rate']}"
        if 'batch_size' in params:
            idStr += f"-B{params['batch_size']}"
        if 'gradient_momentum' in params and params['gradient_momentum'] > 0:
            idStr += f"-_m{params['gradient_momentum']}"
        if 'gradient_type' in params and params['gradient_type'] == "rmsprop" \
                and 'gradient_denominator_momentum' in params \
                and params['gradient_denominator_momentum'] > 0:
            idStr += f"-_a{params['gradient_denominator_momentum']}"
        if 'gradient_type' in params and params['gradient_type'] == "rmsprop" \
                and 'gradient_denominator_min' in params \
                and params['gradient_denominator_min'] > 0:
            idStr += f"-_e{params['gradient_denominator_min']}"
        if 'gradient_type' in params and params['gradient_type'] == "adam" and 'gradient_adam_betas' in params:
            idStr += f"-_b{params['gradient_adam_betas'][0]},{params['gradient_adam_betas'][1]}"
        if 'weight_decay' in params and params['weight_decay'] > 0:
            idStr += f"-_l{params['weight_decay']}"
        if 'greedy_action_sampling' in params and not params['greedy_action_sampling']:
            idStr += "-SAS" # softmax action sampling
        if 'greediness_schedule' in params:
            if params['greediness_schedule'] is None:
                idStr += f"-_e+{generate_greediness_schedule(params)}"
            elif isinstance(params['greediness_schedule'], str) and params['greediness_schedule'].startswith('adaptive:'):
                idStr += "-_eA"
                if params['greediness_schedule'] == 'adaptive:success':
                    idStr += f"+c{params['greediness_min']},{params['greediness_max']},{params['greediness_scale']}"
            else:
                idStr += f"-_e+{params['greediness_schedule']}"
        
        if 'supervisor' in params:
            idStr += f"-SV{params['supervisor']}"
            if 'supervisor_share_schedule' in params:
                idStr += f",{params['supervisor_share_schedule']}"
                
        if 'use_lookahead_tree' in params and params['use_lookahead_tree']:
            idStr += "-LAT"
            if 'lookahead_width' in params:
                idStr += f"+w{params['lookahead_width']}"
            if 'lookahead_depth' in params:
                idStr += f"+d{params['lookahead_depth']}"
            if 'lookahead_frequency' in params and params['lookahead_frequency'] < 1:
                idStr += f"+f{params['lookahead_frequency']}"
            if 'lookahead_collapse_threshold' in params and params['lookahead_collapse_threshold'] > 0:
                idStr += f"+c{params['lookahead_collapse_threshold']}"
                
        if 'singular_action_test_rate' in params and params['singular_action_test_rate'] < 1:
            idStr += f"-SATR{params['singular_action_test_rate']}"
    # END else branch of if 'hard_id' in params
    
    if 'training_epoch' in params:
        idStr += f"-t{params['training_epoch']}"
    
    return idStr

def get_data_directory(params, baseDataDir = GLOBCFG['data_directory']):
    if 'data_directory' in params and params['data_directory'] is not None:
        dataDir = params['data_directory']
    else:
        dataDir = baseDataDir
        
    if 'folder' in params and params['folder'] is not None:
        dataDir += f"/{params['folder']}"
    return dataDir

def find_available_snapshots(dataDir, baseId):
    print(f"scanning for available snapshots in directory: {dataDir}")
    fileNames = [ os.path.basename(f)
                    for f in glob.glob(f"{dataDir}/{baseId}-t*.pt")
                ]
    fullMatches = []
    for fileName in fileNames:
        match = re.fullmatch(f"{re.escape(baseId)}-t([0-9]+)[.]pt", fileName)
        if match:
            fullMatches.append(match)
    snapshotEpochs = [ int(fullMatch.group(1))
                         for fullMatch in fullMatches
                     ]
    snapshotEpochs.sort()
    return snapshotEpochs

def select_epochs(snapshot_epochs, selector):
    if selector == "all":
        selectedEpochs = snapshot_epochs
    elif selector.startswith("except:"):
        selectedEpochs = snapshot_epochs
        for exclEpoch in list_from_str(selector[7:], sep = ',', type = int):
            selectedEpochs.remove(exclEpoch)
    elif selector.startswith("skip:"):
        selectedEpochs = snapshot_epochs[::int(selector[5:])]
    else:
        selectedEpochs = list(set(snapshot_epochs).intersection(
                list_from_str(selector, type = int)
            ))
    return selectedEpochs

def generate_hidden_layer_code(hiddenLayerSpecs):
    network_code = 'L'
    lastLayerCode = None
    layerCodeRepetitions = 0
    for hiddenLayer in hiddenLayerSpecs:
        if isinstance(hiddenLayer, int):
            layerCode = f"D{hiddenLayer}"
        elif isinstance(hiddenLayer, tuple):
            layerCode = hiddenLayer[0] + ",".join([str(v) for v in hiddenLayer[1:]])
        else:
            raise ValueError(f"Invalid layer specification '{hiddenLayer}'.")
        if layerCode == lastLayerCode:
            layerCodeRepetitions += 1
        else:
            if layerCodeRepetitions > 1:
                network_code += f"x{layerCodeRepetitions}"
            network_code += layerCode
            lastLayerCode = layerCode
            layerCodeRepetitions = 1
    if layerCodeRepetitions > 1:
        network_code += f"x{layerCodeRepetitions}"
    return network_code

def generate_epsilon_schedule(seriesParams):
    return Schedule.create_exponential(seriesParams['greediness_scale'] * seriesParams['replay_memory_capacity'], to_value = seriesParams['greediness_min'], from_value = seriesParams['greediness_max'] if 'greediness_max' in seriesParams else 1, time_scale = seriesParams['replay_memory_capacity'], show_time_scale = False)

def generate_greediness_schedule(seriesParams):
    if seriesParams['greediness_schedule'] is None:
        if not 'replay_memory_capacity' in seriesParams:
            seriesParams['replay_memory_capacity'] = seriesParams['replay_memory_size']
        return generate_epsilon_schedule(seriesParams)
    elif isinstance(seriesParams['greediness_schedule'], str) and seriesParams['greediness_schedule'].startswith('adaptive:'):
        return seriesParams['greediness_schedule']
    else:
        return rlenv.util.Schedule.create_from_specs(*seriesParams['greediness_schedule'].split(','))
    