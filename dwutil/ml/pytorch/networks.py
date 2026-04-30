# -*- coding: utf-8 -*-

import time
import math

import numpy as np
#import numba

import torch
from torch import nn
import torch.utils.data
import torch.distributions as dist

from dwutil.conversion import int_to_digits, digits_to_int
from dwutil.rand import parallel_choice

import matplotlib.pyplot as plt

def get_input_dimension(module):
    if isinstance(module, nn.Sequential):
        dim = -1
        index = -1
        while dim < 0:
            index += 1
            dim = get_input_dimension(module[index])
        return dim
    elif isinstance(module, nn.Linear):
        return module.in_features
    else:
        return -1
    
def get_output_dimension(module):
    if isinstance(module, nn.Sequential):
        dim = -1
        index = 0
        while dim < 0:
            index -= 1
            dim = get_input_dimension(module[index])
        return dim
    elif isinstance(module, nn.Linear):
        return module.out_features
    else:
        return -1

class RBM():
    """
        Restricted Boltzmann machine with N_v (= len(self.bias_v)) visible and N_h (= len(self.bias_h)) hidden variables with domains self.values_v and self.values_h, respectively.
        The standard training algorithm is contrastive divergence of order self.cd_order.
    """
    def __init__(self,
                 numVisible = 16,
                 valuesVisible = torch.tensor([0, 1]).float(), # possible values of visible units
                 numHidden = 16,
                 valuesHidden = torch.tensor([0, 1]).float(), # possible values of hidden units
                 cdOrder = 5, # order of contrastive divergence
                 dtype = None,
                 initialization = "gauss",
                 weightOrder = 1.0e-2,
                 biasOrder = 1.0e-1,
                 sampleFinalV = True,
                 sampleFinalH = True): 
        super(RBM, self).__init__()
        
        if dtype is None:
            dtype = valuesVisible.dtype
        
        self.flatten = nn.Flatten()
        if initialization == "fixed":
            self.weights = weightOrder
            self.bias_v = biasOrder[0]
            self.bias_h = biasOrder[1]
        elif initialization == "bernoulli":
            self.weights = torch.where(
                    torch.rand(numVisible, numHidden) < weightOrder,
                    torch.ones(numVisible, numHidden, dtype = dtype),
                    torch.zeros(numVisible, numHidden, dtype = dtype)
                )
            self.bias_v = torch.where(
                    torch.rand(numVisible) < biasOrder,
                    torch.ones(numVisible, dtype = dtype),
                    torch.zeros(numVisible, dtype = dtype)
                )
            self.bias_h = torch.where(
                    torch.rand(numHidden) < biasOrder,
                    torch.ones(numHidden, dtype = dtype),
                    torch.zeros(numHidden, dtype = dtype)
                )
        elif initialization == "uniform":
            self.weights = (2.0 * torch.rand(numVisible, numHidden) - 1.0) * weightOrder
            self.bias_v = (2.0 * torch.rand(numVisible) - 1.0) * biasOrder
            self.bias_h = (2.0 * torch.rand(numHidden) - 1.0) * biasOrder
        else: # default initialization: "gauss"
            if initialization != "gauss":
                print(f"WARNING: Unknown initialization '{initialization}', using Gaussian-distributed weights and biases instead.")
            self.weights = torch.randn(numVisible, numHidden, dtype = dtype) * weightOrder
            self.bias_v = torch.randn(numVisible, dtype = dtype) * biasOrder
            self.bias_h = torch.randn(numHidden, dtype = dtype) * biasOrder
        self.values_v = valuesVisible.type(dtype)
        self.values_h = valuesHidden.type(dtype)
        self.cd_order = cdOrder
        if len(self.values_v) == 2 and self.values_v[0] == 0 and self.values_v[1] == 1:
            # possibly allow activation probabilities instead of visible signals
            # for improved contrastive divergence training
            self.sample_final_v = sampleFinalV
        else:
            self.sample_final_v = True
        if len(self.values_h) == 2 and self.values_h[0] == 0 and self.values_h[1] == 1:
            # possibly allow activation probabilities instead of hidden signals
            # for improved contrastive divergence training
            self.sample_final_h = sampleFinalH
        else:
            self.sample_final_h
        self.dtype = dtype
        
        self.rng = np.random.default_rng()
        
        self.state = None
        self.partition_function = None
        
    def calc_partition_function(self):
        self.partition_function = 0
        
    def loss(self, X):
        batchSize = X.size()[0]
        V = self.flatten(X)
        # H = torch.stack([self.rand_h_given_v(v) for v in V])
        H = self.rands_h_given_v(V)
        # CD-0 contribution, cf. [210402]
        f0 = 0
        for k in range(batchSize):
            f0 += torch.sum( torch.exp(torch.outer(V[k] @ self.weights + self.bias_h, self.values_h)), dim = 1 ).log().sum()
            f0 += V[k] @ self.bias_v
        f0 /= batchSize
        
        # generate CD-n samples
        V, H = self.CD_sample(V, H)
        # CD-n contribution
        fn = 0
        for k in range(batchSize):
            fn += torch.sum( torch.exp(torch.outer(V[k] @ self.weights + self.bias_h, self.values_h)), dim = 1 ).log().sum()
            fn += V[k] @ self.bias_v
        fn /= batchSize
        
        return fn - f0
        
    def CD_sample(self, V, H, sampleFinalV = True, sampleFinalH = True):
        for k in range(self.cd_order):
            # V = torch.stack([self.rand_v_given_h(h) for h in H])
            # H = torch.stack([self.rand_h_given_v(v) for v in V])
            if sampleFinalV or k < self.cd_order - 1:
                V = self.rands_v_given_h(H)
            else:
                V = self.probs_v_given_h(H)[:, :, 1] # pass on activation probabilities instead of samples
            if sampleFinalH or k < self.cd_order - 1:
                H = self.rands_h_given_v(V)
            else:
                H = self.probs_h_given_v(V)[:, :, 1] # pass on activation probabilities instead of samples
        return V, H
    
    def mc_sampler_init(self, thermalizationSteps = None, initialState = None):
        if thermalizationSteps is None:
            thermalizationSteps = len(self.bias_v) * len(self.bias_h)
        
        # draw random visible state
        if initialState is None:
            self.state = torch.from_numpy(np.random.choice(self.values_v, size = len(self.bias_v)))
        else:
            self.state = initialState
            
        # thermalize
        for k in range(thermalizationSteps):
            h = self.rand_h_given_v(self.state)
            self.state = self.rand_v_given_h(h)
            
    def mc_sampler_rand(self, skipSteps = 0, reset = False):
        if reset:
            self.mc_sampler_init(thermalizationSteps = 0)
            
        if self.state is None:
            raise ValueError("The sampler has not been initialized. After training, call mc_sampler_init() to prepare for drawing samples from the trained RBM model.")
        
        for k in range(skipSteps + 1):
            h = self.rand_h_given_v(self.state)
            self.state = self.rand_v_given_h(h)
            
        return self.state
    
    def from_file(directory, fileId,
                  valuesVisible = torch.tensor([0, 1]).float(),
                  valuesHidden = torch.tensor([0, 1]).float(),
                  cdOrder = 1,
                  dtype = None):
        if dtype is None:
            dtype = valuesVisible.dtype
        
        rbm = RBM(valuesVisible = valuesVisible, valuesHidden = valuesHidden, cdOrder = cdOrder, dtype = dtype)
        rbm.weights = torch.from_numpy(np.loadtxt(f"{directory}/{fileId}-weights.txt")).type(dtype)
        rbm.bias_v = torch.from_numpy(np.loadtxt(f"{directory}/{fileId}-vbias.txt").flatten()).type(dtype)
        rbm.bias_h = torch.from_numpy(np.loadtxt(f"{directory}/{fileId}-hbias.txt").flatten()).type(dtype)
        
        #print(f"WEIGHTS: {rbm.weights}")
        #print(f"BIAS_V: {rbm.bias_v}")
        #print(f"BIAS_H: {rbm.bias_h}")
        
        return rbm
        
    def prob_h_given_v(self, v):    
        with torch.no_grad():
            # print(f"shape of W: {self.weights.shape}")
            # print(f"shape of a: {self.bias_v.shape}")
            # print(f"shape of b: {self.bias_h.shape}")
            return nn.functional.softmax(torch.outer(v @ self.weights + self.bias_h, self.values_h), dim = 1)
        
    def probs_h_given_v(self, V):
        """
        Calculate the probabilities p(h_i | v) of all hidden units (i = 0, ..., num_hidden - 1) for each set of visible-unit configurations v in the batch V.

        Parameters
        ----------
        V : torch.Tensor
            Batch of visible-unit configurations.

        Returns
        -------
        torch.Tensor
            A (batch_size x num_hidden x dim_hidden)-dimensional tensor p_{b,j,k} corresponding to the probability that hidden unit j takes the k-th value (from self.values_h) given the b-th sample from the batch.
        """
        with torch.no_grad():
            # print(f"type V: {V.dtype}, type W: {self.weights.dtype}, type bias: {self.bias_h.dtype}, type vals: {self.values_h.dtype}")
            return nn.functional.softmax(
                torch.bmm(
                    torch.unsqueeze(V @ self.weights + self.bias_h, 2),
                    self.values_h.unsqueeze(1).t().expand(size = [len(V), 1, len(self.values_h)])
                ),
                dim = 2
            )
        
    def prob_v_given_h(self, h):
        with torch.no_grad():
            return nn.functional.softmax(torch.outer(self.weights @ h + self.bias_v, self.values_v), dim = 1)
        
    def probs_v_given_h(self, H):
        with torch.no_grad():
            return nn.functional.softmax(
                torch.bmm(
                    torch.unsqueeze(H @ self.weights.t() + self.bias_v, 2),
                    self.values_v.unsqueeze(1).t().expand(size=[len(H), 1, len(self.values_v)])
                ),
                dim = 2
            )
        
    #@numba.jit
    def prob_hindex_from_prob_h_numpy(self, probH):
        dimHidden = len(self.values_h)
        numHidden = len(self.bias_h)
        probHIndex = np.ones(shape = (dimHidden ** numHidden))
        for hIndex in range(len(probHIndex)):
            selection = int_to_digits(hIndex, base = dimHidden, order = numHidden)
            for i in range(numHidden):
                probHIndex[hIndex] *= probH[i, selection[i]]
        return probHIndex
    
    def prob_hindex_from_prob_h(self, probH):
        return torch.from_numpy(self.prob_hindex_from_prob_h(probH.numpy()))
    
    def probs_hindex_from_probs_h_numpy(self, probsH):
        return np.stack([self.prob_hindex_from_prob_h_numpy(probH) for probH in probsH])
        # return torch.stack(list(map(self.prob_hindex_from_prob_h, probsH)))
        
    def probs_hindex_from_probs_h(self, probsH):
        return torch.from_numpy(self.probs_hindex_from_probs_h_numpy(probsH.numpy()))
    
    def rand_h_given_v(self, v):
       with torch.no_grad():
            probs = self.prob_h_given_v(v)
            #print(f"probs = {probs}")
            # return torch.tensor([self.values_h[np.random.choice(len(self.values_h), p = prob)] for prob in probs], dtype = self.dtype)
            return torch.from_numpy(parallel_choice(self.values_h.numpy(), probs.numpy()))
        
    def rands_h_given_v(self, V):
        with torch.no_grad():
            # print(f"shape of V: {V.shape}")
            # print(f"shape of probs: {self.probs_h_given_v(V).shape}")
            # print(f"shape of flattened probs: {self.probs_h_given_v(V).flatten(start_dim = 0, end_dim = 1).shape}")
            probs = self.probs_h_given_v(V)
            return self.rands_h_from_probs_h(probs)
    
    def rands_h_from_probs_h(self, probsH):
        with torch.no_grad():
            probs = probsH.flatten(start_dim = 0, end_dim = 1).numpy()
            return torch.from_numpy(parallel_choice(self.values_h.numpy(), probs)).reshape(shape = (len(probsH), len(self.bias_h)))
    
    def rand_v(self, skipSteps = 0):
        return self.mc_sampler_rand(skipSteps)
    
    def rand_v_given_h(self, h):
       with torch.no_grad():
            probs = self.prob_v_given_h(h)
            #print(f"probs = {probs}")
            # return torch.tensor([self.values_v[np.random.choice(len(self.values_v), p = prob)] for prob in probs], dtype = self.dtype)
            return torch.from_numpy(parallel_choice(self.values_v.numpy(), probs.numpy()))
        
    def rands_v_given_h(self, H):
        with torch.no_grad():
            probs = self.probs_v_given_h(H).flatten(start_dim = 0, end_dim = 1).numpy()
            return torch.from_numpy(
                parallel_choice(self.values_v.numpy(), probs)
            ).reshape(shape = (len(H), len(self.bias_v)))
    
    def reconstruct(self, X):
        V = self.flatten(X)
        # H = torch.stack([self.rand_h_given_v(v) for v in V])
        H = self.rands_h_given_v(V)
        # return torch.stack([self.rand_v_given_h(h) for h in H]).reshape(X.shape)
        return self.rands_v_given_h(H).reshape(shape = X.shape)
    
    def training_step(self, X, learningRate = 1.0e-1):
        batchSize = X.size()[0]
        learningRatePerSample = learningRate / batchSize
        # print(f"RBM step with minibatch of size {batchSize}")
        V = self.flatten(X)
        #print(f"first sample: {V[0]}")
        
        # H = torch.stack([self.rand_h_given_v(v) for v in V])
        if self.sample_final_h:
            H = self.rands_h_given_v(V)
            #print(f"shape of H: {H.shape}")
        else:
            probsH = self.probs_h_given_v(V)
            #print(f"shape of probsH: {probsH.shape}")
            H = probsH[:, :, 1] # pass on activation probabilities instead of samples
            #print(f"shape of H: {H.shape}")
        # print(f"shape of H: {H.shape}")
        
        # # BEGIN TEST
        # self.rands_h_given_v(V)
        # print("test2")
        # p1 = torch.stack([self.prob_h_given_v(v) for v in V])
        # print(p1)
        # p2 = self.probs_h_given_v(V)
        # print(p2)
        # print(p1 == p2)
        # import sys
        # sys.exit(0)
        # # END TEST
        
        # CD-0 ("data average")
        # for every sample v, h in the minibatch (index i),
        # calculate v[k] h[l] and average over samples
        # DEPRECATED: self.weight_updates = learningRatePerSample * torch.mean(torch.stack([torch.outer(V[i], H[i]) for i in range(batchSize)]),
                                                  # dim = 0)
        self.weight_updates = learningRatePerSample * torch.bmm(
                V.unsqueeze(2),
                H.unsqueeze(1)
            ).mean(dim = 0)
        
        # similarly for biases, where the steps are v[k] and h[l], respectively
        self.bias_v_updates = learningRatePerSample * torch.mean(V, dim = 0)
        self.bias_h_updates = learningRatePerSample * torch.mean(H, dim = 0)
        
        if not self.sample_final_h:
            H = self.rands_h_from_probs_h(probsH)
        
        # CD-n ("reconstruction average"): generate samples
        V, H = self.CD_sample(V, H,
                              sampleFinalV = self.sample_final_v,
                              sampleFinalH = self.sample_final_h)
        # CD-n update
        # DEPRECATED self.weight_updates -= learningRatePerSample * torch.mean(torch.stack([torch.outer(V[i], H[i]) for i in range(batchSize)]),
                                                  # dim = 0)
        self.weight_updates -= learningRatePerSample * torch.bmm(
                V.unsqueeze(2),
                H.unsqueeze(1)
            ).mean(dim = 0)
        self.bias_v_updates -= learningRatePerSample * torch.mean(V, dim = 0)
        self.bias_h_updates -= learningRatePerSample * torch.mean(H, dim = 0)
        
        self.weights += self.weight_updates
        self.bias_v += self.bias_v_updates
        self.bias_h += self.bias_h_updates
        
        # discard stationary state representative
        # since weights have changed
        self.state = None
        
       
# --- END OF class RBM -----------------------
# --------------------------------------------

class ExactBinaryRBM(RBM):
    def __init__(self,
               numVisible = 16,
               numHidden = 16,
               dtype = None,
               initialization = "gauss",
               weightOrder = 1.0e-2,
               biasOrder = 1.0e-1):
        super(ExactBinaryRBM, self).__init__(
            numVisible = numVisible,
            valuesVisible = torch.tensor([0, 1]).float(), # possible values of visible units
            numHidden = numHidden,
            valuesHidden = torch.tensor([0, 1]).float(), # possible values of hidden units
            cdOrder = None, # no contrastive divergence used
            dtype = dtype,
            initialization = "gauss",
            weightOrder = 1.0e-2,
            biasOrder = 1.0e-1,
            sampleFinalV = True,
            sampleFinalH = True)
        
#        if dtype is None:
#            dtype = np.float32
#        self.dtype = dtype
#        
#        if initialization == "fixed":
#            self.weights = weightOrder
#            self.bias_v = biasOrder[0]
#            self.bias_h = biasOrder[1]
#        else: # default initialization: "gauss"
#            if initialization != "gauss":
#                print(f"WARNING: Unknown initialization '{initialization}', using Gaussian-distributed weights and biases instead.")
#            self.weights = np.random.normal(size = (numVisible, numHidden)).astype(dtype) * weightOrder
#            self.bias_v = np.random.normal(size = numVisible).astype(dtype) * biasOrder
#            self.bias_h = np.random.normal(size = numHidden).astype(dtype) * biasOrder
        
        self.last_loss = 0.0    
        
    def from_file(directory, fileId,
                  #valuesVisible = np.array([0, 1]).astype(np.float32),
                  #valuesHidden = np.array([0, 1]).astype(np.float32),
                  valuesVisible = torch.tensor([0, 1]).float(),
                  valuesHidden = torch.tensor([0, 1]).float(),
                  dtype = None):
        if dtype is None:
            dtype = valuesVisible.dtype
        
        rbm = ExactBinaryRBM(dtype = dtype)
        rbm.weights = torch.from_numpy(np.loadtxt(f"{directory}/{fileId}-weights.txt")).type(dtype)
        rbm.bias_v = torch.from_numpy(np.loadtxt(f"{directory}/{fileId}-vbias.txt").flatten()).type(dtype)
        rbm.bias_h = torch.from_numpy(np.loadtxt(f"{directory}/{fileId}-hbias.txt").flatten()).type(dtype)
        
        return rbm
        
    def loss(self, X):
        # TODO: implement
        return self.last_loss
    
    def reconstruct(self, X):
        # TODO: implement
        return X
    
    def training_step(self, X, learningRate = 1.0e-1):
        if torch.is_tensor(X):
            with torch.no_grad():
                X = X.numpy().reshape((len(X), len(self.bias_v))).astype(self.dtype).copy()
                return self.__training_step_numpy(X, learningRate)
        else:
            return self.__training_step_numpy(self, X.reshape((len(X), len(self.bias_v))), learningRate)
        
    #@numba.jit
    def TEST__training_step_numpy(self, X, learningRate):
        Y = X + 1.0
        return Y[0]
        
    #@numba.jit
    def __training_step_numpy(self, X, learningRate):
        batchSize = X.shape[0] 
        learningRatePerSample = learningRate / batchSize
        
        print(f"BATCH = {X}")
        
        numVisible, numHidden = len(self.bias_v), len(self.bias_h)
        
        print(f"WEIGHTS = {self.weights}")
        print(f"BIAS_V = {self.bias_v}")
        print(f"BIAS_H = {self.bias_h}")
        
        # evaluate data averages
        print(f"    evaluating data averages")
        #print(f"X.shape = {X.shape}")
        datX = np.mean(X, axis = 0)
        sigH = 1.0 / (1.0 + np.exp(-X @ self.weights.numpy() - self.bias_h.numpy()))
        print(f"sigH = {sigH}")
        datH = np.mean(sigH, axis = 0)
        datXH = np.mean(X.reshape(batchSize, numVisible, 1) * sigH.reshape(batchSize, 1, numHidden), axis = 0)
        #print(f"datXH.shape = {datXH.shape}")
        print(f"datV = {datX}")
        print(f"datH = {datH}")
        print(f"datVH = {datXH}")
        
        # loss contribution 1
        self.last_loss = -np.mean(X * self.bias_v.numpy())
        sumHExpData = np.zeros(batchSize)
        
        # evaluate model averages
        print(f"    evaluating model averages")
        Z = 0.0 # partition function
        numXH = np.zeros((numVisible, numHidden)) # numerator of <X_k H_l>
        
        numX = np.zeros(numVisible) # numerator of <X_k>
        numH = np.zeros(numHidden) # numerator of <H_l>
        
        # monitorSteps = 2**numVisible / 10000
        # monitorCount = 0
        for xIndex in range(2**numVisible):
            # monitorCount += 1
            # if monitorCount >= monitorSteps:
            #     print("    " + str(int(xIndex * 10000 / 2**numVisible) / 100) + " %    ")
            #     monitorCount = 0
            x = np.array(int_to_digits(xIndex, base = 2, order = numVisible))
            
            expAX = math.exp(np.dot(x, self.bias_v.numpy()))
            numX += x * expAX * np.prod(1.0 + np.exp(x @ self.weights.numpy() + self.bias_h.numpy()))
            
            for hIndex in range(2**numHidden):
                h = np.array(int_to_digits(hIndex, base = 2, order = numHidden))
                expBH = math.exp(np.dot(h, self.bias_h.numpy()))
                
                if xIndex == 0:
                    prodWH = self.weights.numpy() @ h
                    numH += h * expBH * np.prod(1.0 + np.exp(prodWH + self.bias_v.numpy()))
                    # loss contribution 2
                    #print(f"prodWH.shape = {prodWH.shape}")
                    #print(f"X.shape = {X.shape}")
                    #print(f"sumHExpData.shape = {sumHExpData.shape}")
                    sumHExpData += expBH * np.exp(X @ prodWH)
                expXWH = math.exp(np.linalg.multi_dot([x, self.weights.numpy(), h]))
                summand = expAX * expBH * expXWH
                Z += summand
                numXH += summand * np.outer(x, h)
        
        print(f"numV = {numX}")
        print(f"numH = {numH}")
        print(f"numVH = {numXH}")
        print(f"Z = {Z}")
             
        # loss contribution 2 (cont'd)
        self.last_loss -= np.log(sumHExpData).mean()
        
        # loss contribution 3
        self.last_loss += math.log(Z)     
           
        # update weights
        print(f"weight updates = {learningRatePerSample * (datXH - numXH / Z)}")
        print(f"bias_v updates = {learningRatePerSample * (datX - numX / Z)}")
        print(f"bias_h updates = {learningRatePerSample * (datH - numH / Z)}")
        self.weights += learningRatePerSample * (datXH - numXH / Z)
        self.bias_v += learningRatePerSample * (datX - numX / Z)
        self.bias_h += learningRatePerSample * (datH - numH / Z)
        
        # discard stationary state representative
        # since weights have changed
        self.state = None

# --- END OF class ExactBinaryRBM ------------
# --------------------------------------------

class IndependentEncodingMachine(nn.Module):
    """
        C ~ \gamma * \sum_{i < j} I(H_i, H_j) - \sum_j I(H_j, Y),
        H_i \in { 0, 1 },
        cf. [210429, 210430]
    """
    def __init__(self,
                 numVisible,
                 numClasses,
                 numHidden = None,
                 encoderLatentDims = [],
                 gamma = 1,
                 dtype = None):
        super(IndependentEncodingMachine, self).__init__()
        
        if dtype is None:
            dtype = torch.float32
        self.dtype = dtype
        
        self.num_visible = numVisible
        self.num_classes = numClasses
        self.gamma = gamma
        
        if numHidden is None:
            numHidden = numVisible
        self.num_hidden = numHidden
        
        self.flatten = nn.Flatten()
        
        lastELDim = numVisible
        self.layer_list = []
        for ELDim in encoderLatentDims:
            self.layer_list.append(
                nn.Sequential(
                    nn.Linear(lastELDim, ELDim),
                    nn.ReLU()
                ).type(dtype)
            )
            lastELDim = ELDim
        self.layer_list.append(
            nn.Sequential(
                nn.Linear(lastELDim, numHidden),
                nn.ReLU()
            ).type(dtype)
        )
        # network output is activation log-probability of each binary encoding state:
        #    f(x)_i = log P(H_i = 1 | X = x)
        
        self.layer_dist = [{} for layer in self.layer_list]
        self.layers = nn.Sequential(*self.layer_list).type(dtype)
        
        self.hidden_prob_samples = None
        self.hidden_prob_sample_labels = None
       
    def estimate_network_dist(self, X, Y):
        X = self.flatten(X)
        with torch.no_grad():
            self.hidden_prob_samples = self.forward(X).exp()
            self.hidden_prob_sample_labels = Y
        
    def forward(self, X):
        X = self.flatten(X)
        activationLogProbs = -self.layers(X)
        return activationLogProbs
        
    def pimfi_loss(self, activationLogProbs, Y):
        """
            Calculate the pairwise-independence, maximal-feature-information (PIMFI)
            loss from the log-activation probabilities of the encoding states
            and the given input.
        """
        EPSILON = 1.0e-5
        
        sampleSize = torch.full((self.num_hidden,), len(Y))
        samplesPerClass = torch.stack([ torch.full((self.num_hidden,), (Y == i).sum()) for i in range(self.num_classes) ])
        
        activationProbs = activationLogProbs.exp()
        # single-unit probability sums
        c1 = activationProbs.sum(dim = 0)
        # pair probability sums
        c2 = (activationProbs.unsqueeze(2) * activationProbs.unsqueeze(1)).sum(dim = 0)
        # code-prob--label
        n = torch.stack([activationProbs[Y == i].sum(dim = 0) for i in range(self.num_classes)])
        
        c1c = sampleSize - c1
        c1c[c1c == 0.0] = EPSILON
        c1[c1 == 0.0] = EPSILON
        S1 = -torch.sum( c1c * c1c.log() )
        S1 -= torch.sum( c1 * c1.log() )
        
        c2cA = sampleSize - c1.unsqueeze(0) - c1.unsqueeze(1) + c2
        c2cA[c2cA == 0.0] = EPSILON
        c2cB = c1.unsqueeze(0) - c2
        c2cB[c2cB == 0.0] = EPSILON
        c2cC = c1.unsqueeze(1) - c2
        c2cC[c2cC == 0.0] = EPSILON
        c2[c2 == 0.0] = EPSILON
        S2 = -torch.sum( c2cA * c2cA.log() )
        S2 -= torch.sum( c2cB * c2cB.log() )
        S2 -= torch.sum( c2cC * c2cC.log() )
        S2 -= torch.sum( c2 * c2.log() )
        
        nc = samplesPerClass - n
        nc[nc == 0.0] = EPSILON
        n[n == 0.0] = EPSILON
        SHY = -torch.sum( nc * nc.log() )
        SHY -= torch.sum( n * n.log() )
        with torch.no_grad():
            loss = (self.gamma * (self.num_hidden - 1) - 1) * S1 - self.gamma * S2 + SHY
            if isnan(loss.item()):
                print(f"S1 = {S1} ({S1.requires_grad}), S2 = {S2} ({S2.requires_grad}), SHY = {SHY} ({SHY.requires_grad})")
                print(f"loss = {loss}")
            r = input()
        return (self.gamma * (self.num_hidden - 1) - 1) * S1 - self.gamma * S2 + SHY
        
    def prob_h(self, H):
        if self.hidden_prob_samples is not None:
            with torch.no_grad():
                return torch.where(H == 0,
                                   1.0 - self.hidden_prob_samples,
                                   self.hidden_prob_samples
                    ).prod(dim = 1).mean().item()
        else:
            raise RuntimeError("Network distribution not initialized, call estimate_network_dist(self, X, Y) first.")
            
    def prob_y_given_h(self, H):
        # cf. [210506]
        # currently only for single sample, no batches
        # TODO: implement directly for batches
        if self.hidden_prob_samples is not None:
            with torch.no_grad():
                rByCat = []
                for catIndex in range(self.num_classes):
                    # find training data from current category
                    selector = (self.hidden_prob_sample_labels == catIndex)
                    rByCat.append( torch.where(H == 0,
                                         1.0 - self.hidden_prob_samples[selector],
                                         self.hidden_prob_samples[selector]
                                     ).prod(dim = 1).sum().item() )
                rByCat = torch.tensor(rByCat)
                return rByCat / rByCat.sum()
        else:
            raise RuntimeError("Network distribution not initialized, call estimate_network_dist(self, X, Y) first.")
            
    def probs_y_given_h(self, H):
        yProbs = []
        for i in range(len(H)):
            yProbs.append(self.prob_y_given_h(H[i]))
        return torch.stack(yProbs)
            
    def sample_hidden_state(self, activationProbs):
        r = torch.rand_like(activationProbs)
        return (r < activationProbs).type(self.dtype)
          
# --- END OF class IndependentEncodingMachine 
# --------------------------------------------      

