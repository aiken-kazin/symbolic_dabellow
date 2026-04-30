#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun  3 10:13:16 2021

@author: lennart
"""

import time

import numpy as np
import numba

import torch
from torch import nn
import torch.utils.data
import torch.distributions as dist

from dwutil.conversion import int_to_digits, digits_to_int
from dwutil.rand import parallel_choice

import matplotlib.pyplot as plt


def get_data_loader(data, batchSize = 20, shuffle = True):
        if isinstance(data, torch.utils.data.DataLoader):
            return data
        elif isinstance(data, torch.utils.data.Dataset):
            #print(f"create data loader with shuffle {shuffle}")
            return torch.utils.data.DataLoader(data,
                                               batch_size = batchSize,
                                               shuffle = shuffle)
        else:
            raise TypeError("Invalid data type: expected torch.utils.data.DataLoader or torch.utils.data.Dataset")

class ClassificationPlatform:
    def __init__(self,
                 model,
                 lossFunction,
                 optimizer,
                 batchSize = 20,
                 shuffleTrainingData = True,
                 device = None,
                 verbosity = 1):
        self.model = model
        self.loss_function = lossFunction
        self.optimizer = optimizer
        self.batch_size = batchSize
        self.shuffle_training_data = shuffleTrainingData
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.verbosity = verbosity
        
        self.num_epochs = 0
        
    
    def train(self, trainingData, batchSize = None):
        """
        Perform one training epoch on the specified training data.

        Parameters
        ----------
        trainingData : torch.utils.data.DataLoader, torch.utils.data.Dataset
            The training data.
        batchSize : int, optional
            The minibatch size. The default is self.batch_size.

        Returns
        -------
        None.

        """
        self.num_epochs += 1
        if self.verbosity > 0:
            print(f"Starting training epoch #{self.num_epochs} ...")
        startTime = time.perf_counter()
        
        if batchSize is None:
            batchSize = self.batch_size
        
        dataLoader = get_data_loader(trainingData, batchSize,
                                     shuffle = self.shuffle_training_data)
        totalLoss = 0.0
        for batch, (X, y) in enumerate(dataLoader):
            X, y = X.to(self.device), y.to(self.device)
            
            self.optimizer.zero_grad()
            
            prediction = self.model(X)
            loss = self.loss_function(prediction, y)
            totalLoss += loss.item()
            loss.backward()
            self.optimizer.step()
            
            if self.verbosity > 1 and (batch+1) % 100 == 0:
                print("    processed {} of {} samples, loss: {}".format((batch+1) * len(X), len(dataLoader.dataset), loss.item()))
        
        endTime = time.perf_counter()
        if self.verbosity > 0:
            print(f"Finished training epoch #{self.num_epochs} in {endTime - startTime} s.")
            
        return totalLoss
    
    def test(self, testData):
        """
        Test the model on the specified test data.

        Parameters
        ----------
        testData : torch.utils.data.DataLoader, torch.utils.data.Dataset
            The test data.

        Returns
        -------
        double
            average loss
        double
            accuracy (fraction of correctly classified test samples)

        """
        dataLoader = get_data_loader(testData)
        
        numSamples = len(dataLoader.dataset)
        testLoss = 0.0
        correctCounts = 0
        
        with torch.no_grad():
            for X, y in dataLoader:
                X, y = X.to(self.device), y.to(self.device)
                
                # evaluate model predictions (log-probabilities)
                # and loss
                predictions = self.model(X)
                testLoss += self.loss_function(predictions, y).item()
                # draw actual class prediction from log-probabilities
                if isinstance(predictions, tuple):
                    # NOTE: This is a hack and suject to change. Need better way of dealing with metadata passed by the network's forward function
                    probs = predictions[0].exp().numpy().astype("float64")
                else:
                    probs = predictions.exp().numpy().astype("float64")
                # due to potential numerical inaccuracies,
                # normalize before sampling:
                probs = probs / np.expand_dims(np.sum(probs, axis = 1), axis = 1)
                # for i, prob in enumerate(probs):
                #     print(f"new {i}: p = {prob}, sum = {prob.sum()}")
                yHat = torch.from_numpy(parallel_choice(len(probs[0]), p = probs))
                # count correct predictions
                correctCounts += (yHat == y).type(self.model.dtype).sum().item()
        
        if self.verbosity > 0:
            print("Finished test:")
            print(f"    avg. loss: {testLoss / numSamples}")
            print(f"    accuracy: {correctCounts * 100 / numSamples} %")
        
        return testLoss / numSamples, correctCounts / numSamples

# --- END OF class ClassificationPlatform ----
# --------------------------------------------

class UnsupervisedPlatform:
    """
        Platform for training and testing of unsupervised neural network models.
    """
    def __init__(self,
                 model,
                 lossFunction,
                 optimizer,
                 batchSize = 20,
                 shuffleTrainingData = True,
                 device = None,
                 verbosity = 1):
        self.model = model
        self.loss_function = lossFunction
        self.optimizer = optimizer
        self.batch_size = batchSize
        self.shuffle_training_data = shuffleTrainingData
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.verbosity = verbosity
        
        self.num_epochs = 0
        
    def train(self, trainingData, batchSize = None):
        self.num_epochs += 1
        if self.verbosity > 1:
            print(f"Starting training epoch #{self.num_epochs} ...")
        startTime = time.perf_counter()
        
        if batchSize is None:
            batchSize = self.batch_size
        
        dataLoader = get_data_loader(trainingData, batchSize,
                                     shuffle = self.shuffle_training_data)
        totalLoss = 0.0
        for batch, X in enumerate(dataLoader):
            X = X.to(self.device)
            
            self.optimizer.zero_grad()
            
            prediction = self.model(X)
            loss = self.loss_function(prediction, X)
            totalLoss += loss.item()
            loss.backward()
            self.optimizer.step()
            
            if self.verbosity > 1 and (batch+1) % 100 == 0:
                print("    processed {} of {} samples, loss: {}".format((batch+1) * len(X), len(dataLoader.dataset), loss.item()))
            
        endTime = time.perf_counter()
        if self.verbosity > 0:
            print(f"Finished training epoch #{self.num_epochs} in {endTime - startTime} s.")
            
        return totalLoss
    
    def test(self, testData):
        dataLoader = get_data_loader(testData)
        
        numSamples = len(dataLoader.dataset)
        testLoss = 0.0
        reconstructionError = 0.0
        
        with torch.no_grad():
            for X in dataLoader:
                X = X.to(self.device)
                prediction = self.model(X)
                testLoss += self.loss_function(prediction, X).item()
                
                Xhat = self.model.reconstruct(prediction).reshape(X.shape)
                reconstructionError += torch.nn.functional.mse_loss(X, Xhat, reduction = "sum").item()
                
        return testLoss / numSamples, reconstructionError / numSamples
                

# --- END OF class UnsupervisedPlatform ------
# --------------------------------------------
    
class RBMPlatform:
    """
        Platform for training and testing restricted Boltzmann machines models (class RBM).
    """
    def __init__(self,
                 model,
                 learningRate = 1.0e-1,
                 batchSize = 20,
                 shuffleTrainingData = True,
                 device = None,
                 verbosity = 1):
        self.model = model
        self.learning_rate = learningRate
        self.batch_size = batchSize
        self.shuffle_training_data = shuffleTrainingData
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.verbosity = verbosity
        
        self.num_epochs = 0
        
        
    def train(self, trainingData, batchSize = None):
        """
        Perform one training epoch on the specified training data.

        Parameters
        ----------
        trainingData : torch.utils.data.DataLoader, torch.utils.data.Dataset
            The training data.
        batchSize : int, optional
            The minibatch size. The default is self.batch_size.

        Returns
        -------
        None.

        """
        self.num_epochs += 1
        if self.verbosity > 1:
            print(f"Starting training epoch #{self.num_epochs} ...")
        startTime = time.perf_counter()
        
        #if self.num_epochs <= 1:
        #    print(f"init weight: {self.model.weights}")
        #    print(f"init bias-v: {self.model.bias_v}")
        #    print(f"init bias-h: {self.model.bias_h}")
        
        if batchSize is None:
            batchSize = self.batch_size
            
        if self.verbosity > 2:
            accLoss = 0.0
        
        dataLoader = get_data_loader(trainingData, batchSize,
                                     shuffle = self.shuffle_training_data)
        for batch, X in enumerate(dataLoader):
            # print(f"batch #{batch}, shape of X: {X.shape}")
            #if batch == 0:
            #    print(f"epoch #{self.num_epochs}, first batch:")
            #    for x in X:
            #        plt.matshow(x.reshape((7,7)).numpy())
            X = X.to(self.device)
            self.model.training_step(X, learning_rate = self.learning_rate)
            
            if self.verbosity > 1 and (batch+1) % 100 == 0:
                print(f"    processed {(batch+1) * len(X)} of {len(dataLoader.dataset)} samples")
            if self.verbosity > 2:
                accLoss += self.model.loss(X)
                print(f"batch loss (#{batch+1}): {self.model.loss(X)}")
                    
                
        endTime = time.perf_counter()
        if self.verbosity > 1:
            print(f"Finished training epoch #{self.num_epochs} in {endTime - startTime} s.")
            if self.verbosity > 2:
                print(f"CD loss: {accLoss / batch}")
            
    def test(self, testData, recon_err_f = nn.functional.mse_loss):
        dataLoader = get_data_loader(testData, len(testData))
        
        reconErr = 0
        for batch, X in enumerate(dataLoader):
            X = X.to(self.device)
            reconErr += recon_err_f(X, self.model.reconstruct(X))
        return self.model.loss(testData.images), reconErr

# --- END OF class RBMPlatform----------------
# --------------------------------------------        

class IndependentEncodingPlatform(ClassificationPlatform):
    def __init__(self,
                 model,
                 lossFunction,
                 optimizer,
                 batchSize = 20,
                 device = None,
                 verbosity = 1):
        super(IndependentEncodingPlatform, self).__init__(model = model,
                                                          lossFunction = lossFunction,
                                                          optimizer = optimizer,
                                                          batchSize = batchSize,
                                                          device = device,
                                                          verbosity = verbosity)
        self.trainingData = None
        
    def train(self, trainingData, batchSize = None):
        self.trainingData = trainingData
        return super().train(trainingData, batchSize)
        
    def test(self, testData):
        # prepare decoder
        X, Y = self.unpack_training_data()
        X, Y = X.to(self.device), Y.to(self.device)
        self.model.estimate_network_dist(X, Y)
        
        # prepare test data
        dataLoader = get_data_loader(testData)
        
        numSamples = len(dataLoader.dataset)
        testLoss = 0.0
        correctCounts = 0
        
        with torch.no_grad():
            for X, y in dataLoader:
                X, y = X.to(self.device), y.to(self.device)
                
                # evaluate model predictions (log-probabilities)
                # and loss
                activationLogProbs = self.model(X)
                #print(f"act-log-probs: {activationLogProbs}")
                testLoss += self.loss_function(activationLogProbs, y).item()
                
                # draw hidden states from activation probabilities
                H = self.model.sample_hidden_state(activationLogProbs.exp())
                
                # evaluate predicted class probabilities from hidden states
                yProbs = self.model.probs_y_given_h(H).type(torch.float64).numpy()
                
                # due to potential numerical inaccuracies,
                # normalize before sampling:
                yProbs = yProbs / np.expand_dims(np.sum(yProbs, axis = 1), axis = 1)
                # for i, prob in enumerate(probs):
                #     print(f"new {i}: p = {prob}, sum = {prob.sum()}")
                yHat = torch.from_numpy(parallel_choice(len(yProbs[0]), p = yProbs))
                # count correct predictions
                correctCounts += (yHat == y).type(self.model.dtype).sum().item()
        
        if self.verbosity > 0:
            print("Finished test:")
            print(f"    avg. loss: {testLoss / numSamples}")
            print(f"    accuracy: {correctCounts * 100 / numSamples} %")
        
        return testLoss / numSamples, correctCounts / numSamples
        
    def unpack_training_data(self):
        if self.trainingData is None:
            raise ValueError("No training data available for unpacking.")
        X = None
        Y = None
        for x, y in get_data_loader(self.trainingData):
            if X is None:
                X = x
                Y = y
            else:
                X = torch.cat((X, x))
                Y = torch.cat((Y, y))
        return X, Y
# --- END OF class IndependentEncodingPlatform 
# --------------------------------------------

