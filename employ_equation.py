#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 24 14:05:23 2022

@author: dabelow
"""

import math
import os
import shutil
import glob
import re
import sys

import sympy
import torch

import rlenv
import isympy

from util_d2qn import get_data_directory, \
                      generate_machine_id, \
                      generate_epsilon_schedule
from util_equation import generate_equation_environment, \
                          generate_equation_generator
                          

# seriesParams = {
#         'folder': 'test',
#         'hard_id': 'test-target',
#         'machine_name': 'test',
#         'layer_code': "LD4000D2000D1000",
#         'network_type': "d2qn",
#         'data_type': torch.float32,
#         'mask_invalid_actions': True,
#         'replay_memory_capacity': 100000,
#         'target_update_skip': 100,
#         'discount_rate': 0.9,
#         'gradient_type': 'sgd',
#         'learning_rate': 0.02,
#         'batch_size': 512,
#         #'momentum': 0.95,
#     # ------------------------------------------
#         'term_size': 5,
#         'stack_size': 5,
#         'number_code': rlenv.envs.NUMBER_CODE_POSITION | rlenv.envs.NUMBER_CODE_VALUE,
#         'number_base': 2,
#         'number_scale': 100,
#         'number_absmax': 5,
#         'network_hidden_dimensions': [4000, 2000, 1000],
#         'greediness_scale': 20.0,
#         'greediness_min': 0.1
#     }
seriesParams = {
        'folder': 'saved',
        #'hard_id': 'reloader3',
        #'machine_name': 'explorer4r-pt4799001',
        'machine_name': 'axb_cint',
        #'machine_name': 'explorer4c-pre+lin-cint-no+root',
        'layer_code': "LD8000D4000D2000",
        'network_type': "d2qn",
        'data_type': torch.float32,
        'mask_invalid_actions': True,
        'replay_memory_capacity': 500000,
        'steps_per_epoch': 4,
        'target_update_skip': 100,
        #'target_update_fraction': 0.01,
        'use_double_q_learning': True,
        'discount_rate': 0.9,
        'gradient_type': 'sgd',
        'learning_rate': 0.05,
        'batch_size': 128,
        #'momentum': 0.2,
    # ------------------------------------------
        'term_size': 5,
        'stack_size': 5,
        'number_code': rlenv.envs.NUMBER_CODE_POSITION | rlenv.envs.NUMBER_CODE_VALUE,
        'number_base': 2,
        'number_scale': 100,
        #'number_complex': True,
        'number_absmax': 5,
        'network_hidden_dimensions': [8000, 4000, 2000],
        'greediness_scale': 10.0,
        'greediness_min': 0.1,
        'greediness_max': 1.0,
        'equation_type': 'axb-cint',
        'rewards': {
            'complete': 3,
            'invalid-action': -1,
            'numerical-overflow': 0,
            'stack-overflow': -0.25,
            'stack-penalty': 1,
            'assumptions-penalty': 0.25
        },
    # -------------------------------------------
        'equation_parameters': None,
    # -------------------------------------------
        'symbols_parentheses_first': False,
        'old_push_term_convention': False
    }
seriesParams['greediness_schedule'] = f"exp,{seriesParams['greediness_scale']},{seriesParams['greediness_min']}"
if 'greediness_max' in seriesParams:
    seriesParams['greediness_schedule'] += f",{seriesParams['greediness_max']}"

print("-- reinforced equation solving --")

# check available snapshots
baseId = generate_machine_id(seriesParams)
print(f"selected model: {baseId}")

searchDir = get_data_directory(seriesParams)
fileNames = [ os.path.basename(f)
                for f in glob.glob(f"{searchDir}/{baseId}-t*.pt")
            ]
print(fileNames)
checkedFileList = [ re.fullmatch(f"{re.escape(baseId)}-t([0-9]+)[.]pt", fileName)
                     for fileName in fileNames
                 ]
snapshotEpochs = []
for checkedFile in checkedFileList:
    if checkedFile:
        snapshotEpochs.append(int(checkedFile.group(1)))
snapshotEpochs.sort()

if len(snapshotEpochs) <= 0:
    print(f"No snapshots found in directory '{searchDir}'.")
    sys.exit(0)

print(f"available snapshots: {snapshotEpochs}")

snapshotIndex = -1
print(f"currently selected: t = {snapshotEpochs[snapshotIndex]}")

eqnGenerator = generate_equation_generator('axb-cint', variable = 'x')
environment, onlineNet = generate_equation_environment(seriesParams)

def _is_integer_axb_equation(lhs, rhs, variable = 'x'):
    x = sympy.Symbol(variable)
    try:
        expr = sympy.expand(lhs - rhs)
        poly = sympy.Poly(expr, x, domain = 'ZZ')
    except Exception:
        return False
    if poly.total_degree() > 1:
        return False
    a = poly.nth(1)
    b_minus_c = poly.nth(0)
    if a == 0:
        return False
    return bool(a.is_integer and b_minus_c.is_integer)

# load selected snapshot epoch
fileName = f"{get_data_directory(seriesParams)}/{baseId}-t{snapshotEpochs[snapshotIndex]}.pt"
platform = rlenv.platforms.D2QPlatform.load_from_file(
            file_name = fileName,
            environment = environment,
            network = onlineNet,
            task_generator = eqnGenerator,
            greediness_schedule = generate_epsilon_schedule(seriesParams),
            #layer_map = lambda n: n+1,
            verbosity = 4
        )
    
while True:
    instr = input("  > ")
    if len(instr) <= 0:
        continue
    
    cmd = instr.split()
    if instr == "q" or instr == "exit":
        break
    elif cmd[0] == "select":
        if len(cmd) == 2:
            try:
                targetEpoch = int(cmd[1])
                snapshotIndex = snapshotEpochs.index(targetEpoch)
                
                # load platform for new target epoch
                fileName = f"{get_data_directory(seriesParams)}/{baseId}-t{snapshotEpochs[snapshotIndex]}.pt"
                platform = rlenv.platforms.D2QPlatform.load_from_file(
                    file_name = fileName,
                    environment = environment,
                    network = onlineNet,
                    task_generator = eqnGenerator,
                    greediness_schedule = generate_epsilon_schedule(seriesParams),
                    verbosity = 4
                )
            except:
                print(f"Invalid epoch specification '{cmd[1]}'.")
        else:
            print("Expected epoch specification after command 'select'.")
    elif cmd[0] == "randomness":
        randomness = 0
        if len(cmd) == 2:
            if cmd[1] == 'default':
                platform.greediness_schedule = generate_epsilon_schedule(seriesParams)
                continue
            else:
                randomness = int(cmd[1])
        platform.greediness_schedule = lambda t: randomness
    elif cmd[0] == "policy":
        if len(cmd) != 2:
            print("Invalid policy specification.")
            
        if cmd[1] == 'greedy':
            platform.greedy_action_sampling = True
        elif cmd[1] == 'softmax':
            platform.greedy_action_sampling = False
        else:
            print("Invalid policy specification.")
    elif cmd[0] == "delete-old-replays":
        if len(cmd) == 1:
            check = input(f"Delete all replay memory files except for snapshot t = {snapshotEpochs[-1]}? ")
            if check == 'y' or check == 'yes':
                for snapshotEpoch in snapshotEpochs[:-1]:
                    fileName = f"{get_data_directory(seriesParams)}/{baseId}-t{snapshotEpoch}.pt.mem"
                    if not os.path.exists(fileName):
                        print(f"    No memory files for snapshot t = {snapshotEpoch}.")
                    else:
                        print(f"    deleting {fileName}")
                        os.remove(fileName)
        else:
            print("No arguments expected for command 'delete-old-replays")
    elif cmd[0].startswith("save-"):
        dataSpec = cmd[0][5:]
        if len(cmd) > 1:
            # copy all specified snapshot epochs
            selectedSnapshots = [ int(arg) for arg in cmd[1:] ]
        else:
            # copy currently selected model
            selectedSnapshots = [snapshotEpochs[snapshotIndex]]
        
        if dataSpec == 'copy' or dataSpec == 'platform':
            for epoch in selectedSnapshots:
                try:
                    print(f"snapshot from t = {epoch}:")
                    srcFileName = f"{get_data_directory(seriesParams)}/{baseId}-t{epoch}.pt"
                    dstFileName = f"{get_data_directory({**seriesParams, **{'folder': 'saved'}})}/{baseId}-t{epoch}.pt"
                    shutil.copyfile(srcFileName, dstFileName)
                    print(f"    copied '{srcFileName}' to '{dstFileName}'")
                    shutil.copyfile(srcFileName + ".mem", dstFileName + ".mem")
                    print("    copied associated replay memory files")
                except:
                    print(f"Failed to copy source '{srcFileName}'.")
        elif dataSpec == 'network':
            if len(cmd) > 1:
                print("Saving multiple networks simultaneously is currently not supported. Select each network individually and call 'save-network' without arguments.")
                continue
            
            try:
                print(f"network from t = {snapshotEpochs[snapshotIndex]}:")
                fileName = f"{get_data_directory(seriesParams)}/{baseId}-t{snapshotEpochs[snapshotIndex]}.onw.pt"
                platform.save_online_network_to_file(fileName)
                print(f"    saved network as '{fileName}'")
            except Exception as exc:
                print(f"Failed to save network as '{fileName}': {exc}.")
        else:
            print(f"Unknown data specification '{dataSpec}' in save request.")
    else:
        # interpret input as equation to be solved
        try:
            eqnLHS, eqnRHS = instr.split('=')
            eqnLHS = sympy.sympify(eqnLHS)
            eqnRHS = sympy.sympify(eqnRHS)
        except:
            print("Invalid equation specification.")
            continue

        if not _is_integer_axb_equation(eqnLHS, eqnRHS, variable = 'x'):
            print("Only equations equivalent to a*x + b = c with integer a,b,c and a!=0 are supported.")
            continue
        
        sln = platform.solve_task(isympy.eqns.ComEquation(eqnLHS, eqnRHS),
                                  step_by_step = True
                                 )
        for branch, (is_finished, equation, assumptions) in sln.items():
            print(f"\nbranch '{branch}':")
            solved, value, indeterminateAssumptions = equation.is_solved_with_assumptions('x', assumptions)
            if solved:
                print(f"    Found solution: x = {value}")
                if len(indeterminateAssumptions) > 0:
                    print("    assuming that")
                    for assumption in indeterminateAssumptions:
                        print(f"     {assumption}")
            else:
                if equation.get_LHS() == equation.get_RHS():
                    print("    Equation is degenerate.")
                elif indeterminateAssumptions is not None:
                    print("    Candidate solution {equation.get_LHS()} = {equation.get_RHS()} violates assumption(s):")
                    for assumption in indeterminateAssumptions:
                        print(f"     {assumption}") 
                else:
                    print(f"    Could not find a solution. Reduced form: {equation.get_LHS()} = {equation.get_RHS()}")
    
