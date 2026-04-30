#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 23 16:37:11 2021

@author: dabelow
"""

from term import Term

class Symbol(Term):
    def __init__(self,
                 label):
        Term.__init__(self)
        self.label = label
        
    def __copy__(self):
        return Symbol(self.label)
    
    def __deepcopy__(self, memo):
        return Symbol(self.label)
        
    def __eq__(self, other):
        if isinstance(other, Symbol):
            return self.label == other.label
        return False
        
    def __str__(self):
        return self.label
    
    def get_commented_string(self):
        c = [self for k in range(len(self.label))]
        return self.label, c
        
    def is_numeric(self): # overrides Term.isnumeric()
        return False