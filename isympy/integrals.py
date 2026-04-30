#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 13 11:48:01 2022

@author: dabelow
"""

import sympy
import torch

from isympy.comterm import ComTerm

class IntegralGuess():
    def __init__(self,
                 target_derivative,
                 guess):
        self.set_target(target_derivative)
        self.set_guess(guess)
        
    def get_guess(self):
        return self.guess
    
    def get_guess_com(self):
        return self.com_guess
    
    def get_target(self):
        return self.target_derivative
    
    def get_target_com(self):
        return self.com_target
    
    def get_taylor_differences(self, variable, x0 = 0, order = 1, dtype = torch.float32, force_calculate = False):
        if self.taylor_diffs is None or force_calculate:
            guessDeriv = self.guess.diff(variable)
            diff = sympy.simplify(self.target_derivative - guessDeriv)
            
            #print(f"target = {self.target_derivative}")
            #print(f"guess = {guessDeriv}")
            #print(f"diff = {diff}")
            #print(f"series = {diff.series(variable, x0 = x0, n = order + 1).removeO()}")
            diffTaylorPoly = sympy.Poly(diff.series(variable, x0 = x0, n = order + 1).removeO(), variable)
            #print(f"diff poly: {diffTaylorPoly}")
            diffTaylorCoeffs = diffTaylorPoly.all_coeffs()
            diffTaylorCoeffs.reverse()
            
            while len(diffTaylorCoeffs) <= order:
                diffTaylorCoeffs.append(0)
            self.taylor_diffs = torch.tensor(diffTaylorCoeffs, dtype = dtype)
        
        return self.taylor_diffs
    
    def get_term(self, offset):
        if offset < 0:
            return self.com_target.get_term(-offset - 1)
        else:
            return self.com_guess.get_term(offset)
        
    def is_valid_offset(self, offset):
        if offset < 0:
            return (-offset <= len(self.com_target))
        else:
            return (offset < len(self.com_guess))
        
    def set_guess(self, sympy_term):
        self.guess = sympy_term
        self.com_guess = ComTerm.from_sympy(sympy_term)
        self.taylor_diffs = None
        
    def set_target(self, sympy_term):
        self.target_derivative = sympy_term
        self.com_target = ComTerm.from_sympy(sympy_term)
        self.taylor_diffs = None