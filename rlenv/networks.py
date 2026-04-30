#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan  5 09:38:21 2022

@author: dabelow
"""

import random
import re

import numpy as np

import torch
from torch import nn

import dwutil.ml.pytorch.networks as dwnetw
import dwutil.ml.pytorch.nn as dwnn

class PolicyNetwork(nn.Module):
    def __init__(self,
                 env,
                 hidden_dimensions):
        super(PolicyNetwork, self).__init__()
        
        self.dtype = env.dtype
        self.flatten = nn.Flatten()
        
        # build network layers
        # input dimension:
        lastHiddenDim = 2 * env.get_size() * len(env.get_symbols())
        layerList = []
        # hidden layers
        for hiddenDim in hidden_dimensions:
            layerList.append(nn.Linear(lastHiddenDim, hiddenDim,
                                       dtype = self.dtype))
            layerList.append(nn.ReLU())
            lastHiddenDim = hiddenDim
        # output dimension:
        layerList.append(nn.Linear(lastHiddenDim,
                                   2 * env.get_size() * len(env.get_actions()),
                                   dtype = self.dtype))
        layerList.append(nn.LogSoftmax())
        self.layers = nn.Sequential(*layerList)
    
    def forward(self, X):
        X = self.flatten(X)
        return self.layers(X)
# END of class PolicyNetwork
#---------------------------------------------------
    
class ValueNetwork(nn.Module):
    def __init__(self,
                 env,
                 hidden_dimensions):
        super(ValueNetwork, self).__init__()
        
        self.dtype = env.dtype
        self.flatten = nn.Flatten()
        
        # build network layers
        # input dimension:
        lastHiddenDim = 2 * env.get_size() * len(env.get_symbols())
        layerList = []
        # hidden layers
        for hiddenDim in hidden_dimensions:
            layerList.append(nn.Linear(lastHiddenDim, hiddenDim,
                                       dtype = self.dtype))
            layerList.append(nn.ReLU())
            lastHiddenDim = hiddenDim
        # output dimension:
        layerList.append(nn.Linear(lastHiddenDim,
                                   1,
                                   dtype = self.dtype))
        self.layers = nn.Sequential(*layerList)
        
    def forward(self, X):
        X = self.flatten(X)
        return self.layers(X)
# END of class ValueNetwork
#---------------------------------------------------

def extension_old_index(newIndex, newDim, oldDim):
    #if newIndex == 18:
    #    print(f"new index: {newIndex}, new dim: {newDim}, old dim: {oldDim}")
    if oldDim <= newDim:
        if newIndex < oldDim:
            return newIndex
        else:
            # new index not represented in old set
            return -1
    else:
        # network is being compressed,
        # no sensible inference of old index
        # from new one
        return -1

class D2QNetwork(nn.Module):
    """
    A Double Deep Q Network operating on envs.Environment.
    Network input: state of environment
    Network output: estimated values (expected future return)
        for the possible actions
    """
    def __init__(self,
                 input_dimension,
                 hidden_layers,
                 output_dimension,
                 dtype = torch.float32):
        super(D2QNetwork, self).__init__()
        
        self.dtype = dtype
        #self.flatten = nn.Flatten()
        
        self.input_dimension = input_dimension
        self.hidden_layers = hidden_layers
        self.hidden_dimensions = []
        self.output_dimension = output_dimension
        
        # build network layers
        # input dimension:
        lastHiddenDim = input_dimension
        layerList = []
        # hidden layers
        for hiddenLayer in hidden_layers:
            hiddenType = None # default: dense
            if isinstance(hiddenLayer, int):
                hiddenType = 'D'
                hiddenDim = hiddenLayer
            elif isinstance(hiddenLayer, tuple):
                hiddenType = hiddenLayer[0]
                if hiddenType == 'D' or hiddenType == 'dense' or hiddenType == 'linear':
                    hiddenDim = hiddenLayer[1]
                elif hiddenType == 'C2':
                    # convolutional layer
                    if len(hiddenLayer) == 3:
                        # only number of filters,
                        # keep other dimensions
                        numFilters = hiddenLayer[1]
                        kernelSize = hiddenLayer[2]
                        hiddenDim = tuple([numFilters] + list(lastHiddenDim[1:]))
                    else:
                        raise ValueError("Invalid specification '{hiddenLayer}' of convolutional layer type.")
                elif hiddenType == 'F':
                    hiddenDim = np.array(lastHiddenDim).prod()
                elif hiddenType == 'P':
                    permutation = list(hiddenLayer[1:])
                    hiddenDim = tuple(np.array(lastHiddenDim)[permutation])
                    print(f"permutation layer: shape {lastHiddenDim} to {hiddenDim}")
            if hiddenType == 'D':
                if isinstance(lastHiddenDim, tuple):
                    layerList.append(nn.Flatten())
                    lastHiddenDim = np.array(lastHiddenDim).prod()
                layerList.append(nn.Linear(lastHiddenDim, hiddenDim,
                                           dtype = self.dtype))
                layerList.append(nn.ReLU())
            elif hiddenType == 'C2':
                layerList.append(nn.Conv2d(in_channels = lastHiddenDim[0],
                                           out_channels = numFilters,
                                           kernel_size = kernelSize,
                                           padding = 'same'))
            elif hiddenType == 'F':
                layerList.append(nn.Flatten())
            elif hiddenType == 'P':
                layerList.append(dwnn.PermutedAxes(permutation))
            else:
                raise ValueError(f"Invalid layer specification '{hiddenLayer}': Unknown layer type '{hiddenType}'.")
                
            self.hidden_dimensions.append(hiddenDim)
            lastHiddenDim = hiddenDim
        # END for hidden_layers
        
        # output dimension:
        layerList.append(nn.Linear(lastHiddenDim,
                                   output_dimension,
                                   dtype = self.dtype))
            
            
        
        # initialization (for testing/debugging):
        #for layer in layerList:
        #    if isinstance(layer, nn.Linear):
        #        nn.init.constant_(layer.weight, 0.001)
        #        nn.init.constant_(layer.bias, 0.01)
            
        # register in module
        self.layers = nn.Sequential(*layerList)
        
    def __copy__(self):
        # NOTE: shallow copy, adopts only the layer dimensions,
        # but not the values of weights and biases;
        # transfer the state dictionary to obtain
        # a full copy
        return D2QNetwork(input_dimension = self.input_dimension,
                          hidden_layers = self.hidden_layers,
                          output_dimension = self.output_dimension,
                          dtype = self.dtype)
    
    def adopt(self, predecessor,
              old_in_index = None,
              old_out_index = None,
              relative_extension_weight = 0.1,
              allow_resize = False):
        
        if old_in_index is None:
            old_in_index = lambda newIndex: extension_old_index(newIndex, dwnetw.get_input_dimension(self.layers), dwnetw.get_input_dimension(predecessor.layers))
        
        if old_out_index is None:
            old_out_index = lambda newIndex: extension_old_index(newIndex, dwnetw.get_output_dimension(self.layers), dwnetw.get_output_dimension(predecessor.layers))
        
        with torch.no_grad():
            for layerIndex, (newLayer, oldLayer) in enumerate(zip(self.layers, predecessor.layers)):
                
                if isinstance(newLayer, nn.Linear):
                    if (not allow_resize) and (newLayer.in_features != oldLayer.in_features or newLayer.out_features != oldLayer.out_features):
                        raise RuntimeError(f"Cannot adopt parameters from source network due to tncompatible dimensions at layer {layerIndex} (linear). Target is {newLayer.in_features}x{newLayer.out_features}, but source is {oldLayer.in_features}x{oldLayer.out_features}.")
                        
                    weightStdDev = relative_extension_weight * torch.std(oldLayer.weight)
                    biasStdDev = relative_extension_weight * torch.std(oldLayer.bias)
                    
                    # copy weights
                    for newJ in range(newLayer.out_features):
                        if layerIndex == len(self.layers) - 1:
                            #print("old_out_index: newJ = {newJ}")
                            oldJ = old_out_index(newJ)
                        else:
                            #print(f"extension_old_index: newJ = {newJ}")
                            oldJ = extension_old_index(newJ, newLayer.out_features, oldLayer.out_features)
                        
                        #print(f"old: {oldJ} to new: {newJ}")
                        
                        if oldJ >= 0:
                            newLayer.bias[newJ] = oldLayer.bias[oldJ]
                            for newI in range(newLayer.in_features):
                                if layerIndex == 0:
                                    oldI = old_in_index(newI)
                                else:
                                    oldI = extension_old_index(newI, newLayer.in_features, oldLayer.in_features)
                                #print(f"old: {oldI},{oldJ} to new: {newI},{newJ}")
                                if oldI >= 0:
                                    newLayer.weight[newJ, newI] = oldLayer.weight[oldJ, oldI]
                                else: # oldI < 0
                                    newLayer.weight[newJ, newI] = random.gauss(0, weightStdDev)
                        else: # oldJ < 0
                            newLayer.bias[newJ] = random.gauss(0, biasStdDev)
                            for newI in range(newLayer.in_features):
                                newLayer.weight[newJ, newI] = random.gauss(0, weightStdDev)
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, X):
        #print(f"X.device = {X.device}")
        #for param in self.parameters():
        #    print(f"self.device = {param.device}")
        #print(f"X: {X.shape}")
        #X = self.flatten(X)
        #print(f"flattened: {X.shape}")
        return self.layers(X)
    
    def transform_state_dict(state_dict, layer_map = None):
        if layer_map is None:
            return state_dict
        
        #print(f"old dict: {state_dict}")
        newDict = {}
        for key, value in state_dict.items():
            keyCheck = re.fullmatch("layers\.([0-9]+)\.(.*)", key)
            if keyCheck:
                newIndex = layer_map(int(keyCheck.group(1)))
                newDict[f"layers.{newIndex}.{keyCheck.group(2)}"] = value
            else:
                newDict[key] = value
        #print(f"new dict: {newDict}")
        
        return newDict
                
# END of class D2QNetwork
#---------------------------------------------------
