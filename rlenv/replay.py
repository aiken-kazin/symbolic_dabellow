#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan  5 15:42:56 2022

@author: dabelow
"""

import itertools
import random
from collections import deque, namedtuple
import sortedcontainers

import numpy as np
import torch

import rlenv.monitors
import rlenv.util

ReplayTransition = namedtuple("ReplayTransition",
                              ('from_state', 'action', 'to_state', 'reward'))
# class ReplayTransition():
#     def __init__(self,
#                  from_state,
#                  action,
#                  to_state,
#                  reward):
#         self.from_state = from_state
#         self.action = action
#         self.to_state = to_state
#         self.reward = reward
        
#     def __str__(self):
#         return f"ReplayTransition(from_state={self.from_state}, action={self.action}, to_state={self.to_state}, reward={self.reward})"

class PrioritizedReplayTransition(namedtuple("_PrioritizedReplayTransition", ReplayTransition._fields + ('priority',))):
    # def __new__(cls,
    #             from_state,
    #             action,
    #             to_state,
    #             reward,
    #             priority):
    #     #self = super(PrioritizedReplayTransition, cls).__new__(cls, from_state, action, to_state, reward)
    #     #ReplayTransition.__init__(self, from_state, action, to_state, reward)
        
    #     self.priority = priority
        
    #     return self
    
    # def __repr__(self):
    #     return f"PrioritizedReplayTransition(from_state={self.from_state}, action={self.action}, to_state={self.to_state}, reward={self.reward}, priority={self.priority})"
    
    def __eq__(self, other):
        return self is other
        #return super().__eq__(other) and isinstance(other, PrioritizedReplayTransition) and self.priority == other.priority
    
    def __ne__(self, other):
        return not self.__eq__(other)
    
    def extract_negative_priority(trans):
        return -trans.priority
    
    
class ReplayMemory():
    def __init__(self,
                 size,
                 include_last_transitions = 0):
        self.memory = deque([], maxlen = size)
        self.include_last_transitions = include_last_transitions
        
    def __getitem__(self, index):
        return self.memory[index]
        
    def __len__(self):
        return len(self.memory)
    
    def __setitem__(self, index, value):
        self.memory[index] = value
    
    def generate_sample(self, size):
        # debugging: use first batch in memory
        #return list(self.memory)[:size]
        
        if self.include_last_transitions > 0:
            print(f"including last {self.include_last_transitions} transitions")
            return random.sample(self.memory, size - self.include_last_transitions) + list(itertools.islice(self.memory, len(self.memory) - self.include_last_transitions, None))
        else:
            return random.sample(self.memory, size)
    
    def get_capacity(self):
        return self.memory.maxlen
    
    def get_statistics(self):
        actionCounts = {}
        accReward = 0
        numPosReward = 0
        numNegReward = 0
        for transition in self.memory:
            if transition.action in actionCounts:
                actionCounts[transition.action] += 1
            else:
                actionCounts[transition.action] = 1
            
            accReward += transition.reward
            if transition.reward > 0:
                numPosReward += 1
            elif transition.reward < 0:
                numNegReward += 1
        
        return {
                'action-counts': actionCounts,
                'reward-total': accReward,
                'reward-num-positive': numPosReward,
                'reward-num-negative': numNegReward,
                'transition-count': len(self.memory)
            }
    
    def get_last_actions(self, n):
        return [transition.action for transition in itertools.islice(self.memory, len(self.memory) - n, len(self.memory))]
    
    def push(self, *args):
        self.memory.append(ReplayTransition(*args))
        
class PrioritizedReplayMemory(ReplayMemory):
    def __init__(self,
                 size,
                 alpha,
                 beta,
                 dtype = torch.float32,
                 device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        ReplayMemory.__init__(self,
                              size = 0,
                              include_last_transitions = 0)
        self.capacity = size
        self.alpha = alpha
        self.beta = beta
        self.dtype = dtype
        self.device = device
        
    def __getstate__(self):
        state = self.__dict__.copy()
        if isinstance(self.beta, rlenv.util.Schedule):
            del state['beta']
            state['beta.name'] = self.beta.name
        return state
    
    def __setstate__(self, state):
        if 'beta.name' in state:
            betaSpecs = state['beta.name'].split(',')
            state['beta'] = rlenv.util.Schedule.create_from_specs(*betaSpecs)
        # if isinstance(self.beta, rlenv.util.Schedule):
        #     if 'beta.name' not in state or self.beta.name != state['beta.name']:
        #         print(f"WARNING It seems that the PrioritizedReplayMemory to be loaded used a different beta schedule ({state['beta.name']}) than the target ({self.beta}), but the schedule cannot be restored.")
        # elif 'beta.name' in state:
        #     print(f"WARNING It seems that the PrioritizedReplayMemory to be loaded used a different beta schedule ({state['beta.name']}) than the target ({self.beta}), but the schedule cannot be restored.")
        
        if 'priority_offset' not in state:
            state['priority_offset'] = 1.0e-8
        
        self.__dict__.update(state)
            
    
    def generate_sample(self, size):
        raise NotImplementedError("PrioritizedReplayMemory is abstract, does not implement generate_sample method.")
    
    def get_batch_weights(self):
        raise NotImplementedError("PrioritizedReplayMemory is abstract, does not implement get_batch_weights method.")
    
    def get_capacity(self):
        return self.capacity
    
    def get_weights(self, t = 0):
        if isinstance(self.beta, rlenv.util.Schedule):
            beta = self.beta(t)
        else:
            beta = self.beta
        return self.get_batch_weights() ** beta
    
    def push(self, *args):
        raise NotImplementedError("PrioritizedReplayMemory is abstract, does not implement push method.")
        
    def update_priority(self, transition, new_priority):
        raise NotImplementedError("PrioritizedReplayMemory is abstract, does not implement update_priority method.")
        
    def update_priorities(self, transitions, new_priorities):
        for trans, prio in zip(transitions, new_priorities):
            self.update_priority(trans, prio)
            
class RankReplayMemory(PrioritizedReplayMemory):
    def __init__(self,
                 size,
                 num_segments,
                 alpha,
                 beta,
                 dtype = torch.float32,
                 device = torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        PrioritizedReplayMemory.__init__(self,
                                         size = size,
                                         alpha = alpha,
                                         beta = beta,
                                         dtype = dtype,
                                         device = device)
        
        self.memory = sortedcontainers.SortedKeyList(key = PrioritizedReplayTransition.extract_negative_priority)
        self.num_segments = num_segments
        self.segment_bounds = None
        self.importance_sampling_weights = None
        
    def _calculate_segment_bounds(self, num_segments):
        if num_segments > len(self.memory):
            num_segments = len(self.memory)
            
        self.num_segments = num_segments
        #print(f"calculate bounds for {self.num_segments} segments")
        
        # rank-based approach
        segProb = 1.0 / self.num_segments
        rankProbs = 1.0 / np.arange(1, len(self.memory) + 1, dtype = np.float)
        rankProbs  = rankProbs ** self.alpha
        rankProbs /= rankProbs.sum()
        
        self.segment_bounds = [0]
        self.importance_sampling_weights = []
        accProb = rankProbs[0]
        for index in range(1, len(self.memory)):
            accProb += rankProbs[index]
            if accProb > segProb:
                #relOverweight = (accProb - segProb) / segProb
                # if index <= self.segment_bounds[-1] + 1:
                #     nextBound = index
                #     accProb = relOverweight * segProb
                # elif relOverweight < 0.5:
                #     nextBound = index
                #     accProb = relOverweight * segProb
                # else:
                #     nextBound = index + 1
                #     accProb = (relOverweight - 1.0) * segProb
                nextBound = index
                accProb -= segProb
                    
                self.importance_sampling_weights.append(nextBound - self.segment_bounds[-1])
                self.segment_bounds.append(nextBound)
                
        if self.segment_bounds[-1] != len(self.memory):
            if len(self.segment_bounds) <= self.num_segments:
                self.segment_bounds.append(len(self.memory))
                self.importance_sampling_weights.append(len(self.memory) - self.segment_bounds[-1])
            else:
                self.segment_bounds[-1] = len(self.memory)
                self.importance_sampling_weights[-1] = self.segment_bounds[-1] - self.segment_bounds[-2]
                
        #if len(self.segment_bounds) - 1 != self.num_segments:
        #    raise RuntimeError(f"Fatal: {len(self.segment_bounds)}!")
            
        self.importance_sampling_weights = torch.tensor(self.importance_sampling_weights, dtype = self.dtype, device = self.device)
        self.importance_sampling_weights *= self.num_segments / len(self.memory)
        self.importance_sampling_weights /= self.importance_sampling_weights.max()
        #print(f"determined segment bounds: {self.segment_bounds}")
        #print(f"num segments: {len(self.segment_bounds) - 1}")
        #print(f"and weights: {self.importance_sampling_weights}")
        
    def generate_sample(self, size):
        if size != self.num_segments or self.segment_bounds is None:
            #print(f"Batch size ({size}) does not match current number of segments ({self.num_segments}), adjusting segment bounds.")
            self._calculate_segment_bounds(size)
            
        # draw one element randomly from each segment
        sample = []
        for segIndex in range(size):
            randIndex = random.randrange(self.segment_bounds[segIndex], self.segment_bounds[segIndex+1])
            sample.append(self.memory[randIndex])
        return sample
    
    def get_batch_weights(self):
        return self.importance_sampling_weights
    
    def push(self, *args):
        if len(args) == 4:
            if len(self.memory) > 0:
                newTransition = PrioritizedReplayTransition(*args, priority = self.memory[-1].priority)
            else:
                newTransition = PrioritizedReplayTransition(*args, priority = 1)
        elif len(args == 5):
            newTransition = PrioritizedReplayTransition(*args)
        else:
            raise ValueError(f"The provided argument list '{args}' does not specify a valid prioritized replay transition.")
        
        oldSize = len(self.memory)
        
        #print(f"replay memory filling: {100*len(self.memory) / self.capacity} %")
        while len(self.memory) >= self.capacity:
            self.memory.pop(-1)
        self.memory.add(newTransition)
        
        newSize = len(self.memory)
        if oldSize != newSize:
            # need to re-calculate segment bounds
            self.segment_bounds = None
        
    def update_priority(self, transition, new_priority):
        #print(f"update transition: {transition}")
        #print(f"transition under action {transition.action}")
        #print(f"priority: {transition.priority} -> {new_priority}")
        self.memory.remove(transition)
        self.memory.add(transition._replace(priority = new_priority))
        
class SumTreeReplayMemory(PrioritizedReplayMemory):
    # cf. [220309]
    def __init__(self,
                 size,
                 alpha,
                 beta,
                 dtype = torch.float32,
                 device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 priority_offset = 1.0e-8):
        PrioritizedReplayMemory.__init__(self,
                                         size = 1 << (size-1).bit_length(), # round up to closest power of 2
                                         alpha = alpha,
                                         beta = beta,
                                         dtype = dtype,
                                         device = device)
        
        self.priority_offset = priority_offset
        
        self.memory = []
        self.insertion_index = 0
        self.tree = np.zeros(2 * self.capacity - 1)
        self.last_batch = None
        
    def generate_sample(self, size):
        self.last_batch = self._get_priority_uniform_indices(size)
        #print(f"batch indices: {self.last_batch}")
        
        sample = [self.memory[index] for index in self.last_batch]
        self.importance_sampling_weights = torch.tensor(
                [1.0 / self.tree[self.capacity - 1 + index] for index in self.last_batch],
                dtype = self.dtype,
                device = self.device
            )
        self.importance_sampling_weights /= self.importance_sampling_weights.max()
        
        return sample
    
    def get_batch_weights(self):
        return self.importance_sampling_weights
    
    def _get_priority_uniform_indices(self,
                                      numSamples,
                                      levelOffset = 0,
                                      node = 0):
        if numSamples <= 0:
            return []
        
        if levelOffset >= self.capacity - 1:
            # reached leaf level
            return [node] * numSamples
        
        nextLevelOffset = (levelOffset << 1) + 1
        leftNode = (node << 1)
        rightNode = leftNode + 1
        
        # choose fraction of samples from left and right
        # subtrees according to their priority share
        exactSamplesFromLeft = numSamples * self.tree[nextLevelOffset + leftNode] / self.tree[levelOffset + node]
        samplesFromLeft = int(exactSamplesFromLeft)
        if random.random() < exactSamplesFromLeft - samplesFromLeft:
            samplesFromLeft += 1
        
        return self._get_priority_uniform_indices(samplesFromLeft, nextLevelOffset, leftNode) + self._get_priority_uniform_indices(numSamples - samplesFromLeft, nextLevelOffset, rightNode)
    
    def print_tree(self, numberWidth = 4, space = ' '):
        levelOffset = self.capacity - 1
        levelSize = self.capacity
        levelSpace = space
        while levelOffset > 0:
            for node in range(levelSize):
                print(f"{levelSpace}{self.tree[levelOffset + node]:{numberWidth}}{levelSpace}", end = '')
            print()
            levelOffset >>= 1
            levelSize >>= 1
            levelSpace = 2*levelSpace + ' ' * (numberWidth//2)
        print(f"{levelSpace}{self.tree[0]:{numberWidth}}{levelSpace}")
    
    def push(self, *args):
        if len(args) == 4:
            if len(self.memory) > 0:
                newTransition = PrioritizedReplayTransition(*args, priority = self.memory[-1].priority)
            else:
                newTransition = PrioritizedReplayTransition(*args, priority = 1)
        elif len(args == 5):
            newTransition = PrioritizedReplayTransition(*args)
        else:
            raise ValueError(f"The provided argument list '{args}' does not specify a valid prioritized replay transition.")
        
        if self.priority_offset > 0:
            newTransition = newTransition._replace(priority = newTransition.priority + self.priority_offset)
        
        if len(self.memory) < self.capacity:
            # append sample to memory
            self.memory.append(newTransition)
            self.insertion_index = len(self.memory) - 1
        else:
            # replace oldest sample by new transition
            self.memory[self.insertion_index] = newTransition
        self._update_tree(self.insertion_index, newTransition.priority ** self.alpha)
        
        self.insertion_index += 1
        if self.insertion_index >= self.capacity:
            self.insertion_index = 0   
    
    def _update_tree(self, leaf, new_weight):
        levelOffset = self.capacity - 1
        node = leaf
        diff = new_weight - self.tree[levelOffset + node]
        # update intermediate nodes
        while levelOffset > 0:
            self.tree[levelOffset + node] += diff
            node >>= 1
            levelOffset >>= 1
            
        # update root
        self.tree[0] += diff
    
    def update_priorities(self, transitions, new_priorities):
        # NOTE: transitions must match last batch
        if len(transitions) != len(self.last_batch):
            raise ValueError("Priority update can only be carried out on the last batch.")
        
        for index, transition, newPriority in zip(self.last_batch, transitions, new_priorities):
            trans = self.memory[index]
            #if trans != transition:
            #    print(f"memory: {trans}")
            #    print(f"batch: {transition}")
            #    raise ValueError("Priority update can only be carried out on the last batch.")
            
            self.memory[index] = trans._replace(priority = newPriority)
            self._update_tree(leaf = index, new_weight = newPriority ** self.alpha)
# END class SumTreeReplayMemory

class MonitoringReplayMemory(ReplayMemory):
    def __init__(self,
                 size,
                 sample_size = None,
                 include_last_transitions = 0):
        ReplayMemory.__init__(
                self,
                size = size,
                include_last_transitions = include_last_transitions
            )
        
        self.transition_monitors = deque([], maxlen = int(sample_size) if sample_size else size)
        self.monitoring_share = self.transition_monitors.maxlen / self.get_capacity()
        self.analyzed_monitors = []
        
    def analyze_monitor(self, index):
        monitor = self.transition_monitors[index]
        analysis = {
                'action_index': monitor.action_index,
                'reward': monitor.reward,
                'epochs': monitor.t_history,
                'q_values': monitor.q_history
            }
        self.analyzed_monitors.append(analysis)
        
    def get_monitoring_capacity(self):
        return self.transition_monitors.maxlen
        
    def push(self, *args):
        # overrides ReplayMemory.push
        
        monitoring = (random.random() < self.monitoring_share)
        
        # check if a transition will drop out of memory
        # upon appending the current one to the stack
        if monitoring and len(self) >= self.get_capacity():
            # analyze drop-out entry
            self.analyze_monitor(0)
        
        # push transition to inherited memory
        ReplayMemory.push(self, *args)
        
        if monitoring:
            # add a corresponding monitor
            transition = self.memory[-1]
            self.transition_monitors.append(
                rlenv.monitors.TransitionMonitor(
                    state_tensor = transition.from_state,
                    action_index = transition.action,
                    reward = transition.reward
                )    
            )
        
    def record(self, platform):
        for monitor in self.transition_monitors:
            qValues, actionMask = platform.evaluate_actions(monitor.state_tensor)
            monitor.push_record(
                platform.training_epoch_count,
                qValues[0, monitor.action_index].item()
            )
        
    

