#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug  1 16:54:51 2022

@author: dabelow
"""

import copy
from collections import deque
import random

import numpy as np
import torch

import multiprocessing

def _lookahead_node_expand_leaves(node, actions, mask_invalid_actions, max_width):
    node.expand_leaves(
            actions,
            mask_invalid_actions = mask_invalid_actions,
            max_width = max_width
        )


class LookaheadNode():
    def __init__(self,
                 environment,
                 action_index = None,
                 reward = 0,
                 parent = None,
                 children = None,
                 is_valid_action = True,
                 qValue = None):
        self.environment = environment
        self.action_index = action_index
        self.reward = reward
        
        self.parent = parent
        
        if children is None:
            self.children = deque([])
        else:
            self.children = deque(children)
        
        self.q_value = qValue
        self.is_evaluated = False # whether or not all children have been evaluated
    
    def evaluate(self, platform, state_tensor_ref = None, force_evaluation = False, evaluate_children = True):
        #print(f"call to evaluate {self}:") #DEBUG
        #print(f"evaluated?={self.is_evaluated}; force={force_evaluation}") #DEBUG
        if len(self.children) > 0:
            if force_evaluation or not self.is_evaluated:
                # evaluate Q values for all children
                try:
                    state_tensor_ref = self.environment.get_state_tensor()
                except Exception as err:
                    print(f"Cannot evaluate children of current state because of invalid tensor representation: {err}")
                    print(f"{self.environment}")
                    # set as "evaluated" to be skipped next time
                    self.is_evaluated = False
                    return
                qValues, actionMask = platform.evaluate_actions(state_tensor_ref)
                qValues = qValues[0]
                for child in self.children:
                    child.q_value = qValues[child.action_index].item()
                    child.is_valid_action = actionMask[child.action_index]
                self.is_evaluated = True
                    
            if evaluate_children:
                # ask children to evaluate Q values for their children
                for child in self.children:
                    child.evaluate(
                        platform,
                        state_tensor_ref = state_tensor_ref,
                        force_evaluation = force_evaluation
                    )
    
    def expand(self,
               actions,
               mask_invalid_actions = True,
               max_width = None):
        if self.is_terminal():
            return
        
        #if not isinstance(actions, list):
        #    return self.expand(
        #        [actions],
        #        mask_invalid_actions = mask_invalid_actions,
        #        max_width = max_width
        #    )
        
        if max_width is None:
            max_width = len(actions)
        
        if len(self.children) + len(actions) > max_width:
            # can explore only subset of all suggested actions,
            # shuffle action list to enforce random selection
            if not isinstance(actions, list):
                actions = list(actions)
            random.shuffle(actions)
        
        for action in actions:
            if len(self.children) >= max_width:
                # reached maximal width, abort
                break
            
            if isinstance(action, int):
                actionIndex = action
                action = self.environment.get_action(actionIndex)
            else:
                actionIndex = self.environment.get_action_index(action)
            
            if mask_invalid_actions and not action.can_do(self.environment):
                # invalid action for present environment, skip
                #print(f"lookahead skip action: cannot perform {action} in current state") #DEBUG
                continue
            #else: #DEBUG
            #    print(f"lookahead explore: {action}") #DEBUG
            branchedEnv = self.environment.clone(1)[0]
            status = branchedEnv.step(actionIndex)
            
            # check for branching
            numSubBranches = branchedEnv.get_num_branches()
            if numSubBranches > 1:
                # select and follow random branch
                status = branchedEnv.select_branch(random.randrange(0, numSubBranches))
                
            reward = branchedEnv.get_reward(status)
            self.children.append(
                    LookaheadNode(
                        environment = branchedEnv,
                        action_index = actionIndex,
                        reward = reward,
                        parent = self
                    )
                )
            # new children added, requires re-evaluation
            self.is_evaluated = False
            
    def expand_leaves(self,
                      actions,
                      mask_invalid_actions = True,
                      max_width = None,
                      num_threads = 1):
        if len(self.children) <= 0:
            self.expand(actions = actions,
                        mask_invalid_actions = mask_invalid_actions,
                        max_width = max_width)
        else:
            if num_threads > 1:
                #print(f"spread expansion across {num_threads} threads")
                with multiprocessing.Pool(num_threads) as pool:
                    pool.starmap(
                        _lookahead_node_expand_leaves,
                        [(child, actions, mask_invalid_actions, max_width) for child in self.children])
            else:
                #print("expand in single thread")
                for child in self.children:
                    child.expand_leaves(
                        actions,
                        mask_invalid_actions = mask_invalid_actions,
                        max_width = max_width
                    )
            
    def find_child(self, action_index):
        for child in self.children:
            if child.action_index == action_index:
                return child
        return None
    
    def get_action_value_data(self):
        actions = []
        qValues = []
        for child in self.children:
            actions.append(child.action_index)
            qValues.append(child.q_value)
            #if child.q_value is None:
            #    print(f"WARNING Unevaluated child node encountered: {child}")
            #    print("Tree emanating from requested node:")
            #    self.print()
        #print("collected actions:") #DEBUG
        #for action, q in zip(actions, qValues): #DEBUG
        #    print(f"{action}, Q={q}") #DEBUG
        return np.array(actions), torch.tensor(qValues)
    
    def get_finished_leaves(self):
        finishedLeaves = []
        for child in self.children:
            if child.is_finished():
                finishedLeaves.append(child)
            else:
                finishedLeaves += child.get_finished_leaves()
        return finishedLeaves
    
    def get_terminal_leaves(self):
        terminalLeaves = []
        for child in self.children:
            if child.is_terminal():
                terminalLeaves.append(child)
            else:
                terminalLeaves += child.get_terminal_leaves()
        return terminalLeaves
    
    def is_finished(self):
        return self.environment.is_finished()
    
    def is_terminal(self):
        return self.environment.is_finished() or self.environment.is_bad()
    
    def kill_siblings(self):
        if self.parent is not None:
            self.parent.children = [self]
        
    def print(self,
              print_environment = True,
              print_metadata = True,
              level = '0'):
        print(f"LAT LEVEL {level}")
        if print_environment:
            print(f"{self.environment}")
        if print_metadata:
            print(f"action index: {self.action_index}")
            print(f"evaluated?: {self.is_evaluated}")
            print(f"Q value: {self.q_value}")
            print(f"reward: {self.reward}")
        if len(self.children) <= 0:
            print("LEAF")
        else:
            print("")
            print(f"CHILDREN AT LEVEL {level}:")
            for childIndex, child in enumerate(self.children):
                child.print(
                    level = f"{level}.{childIndex}",
                    print_environment = print_environment
                )
        
# END class Lookahead Node

class LookaheadTree():
    def __init__(self,
                 root_node = None,
                 target_width = 0,
                 target_depth = 0):
        self.root = root_node
        self.target_width = target_width
        self.target_depth = target_depth
# END class LookaheadTree