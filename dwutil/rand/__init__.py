# -*- coding: utf-8 -*-

import numpy as np

def parallel_choice(values, p):
    if isinstance(values, int):
        values = np.array(range(values))
    elif isinstance(values, range):
        values = np.array(values)
        
    # print(f"values: {values}")
    # print(f"shape of p: {p.shape}")
    cumProbs = p.cumsum(axis = 1)
    uniformSamples = np.random.rand(len(cumProbs), 1)
    return values.take((uniformSamples < cumProbs).argmax(axis = 1))
