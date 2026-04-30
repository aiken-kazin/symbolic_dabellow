#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 23 16:40:23 2021

@author: dabelow
"""

from term import Term

class Number(Term):
    def __init__(self,
                 value):
        Term.__init__(self)
        self.value = value
        
    def __copy__(self):
        return Number(self.value)
    
    def __deepcopy__(self, memo):
        return Number(self.value)
        
    def __eq__(self, other):
        if isinstance(other, Number):
            return self.value == other.value
        return False
    
    def __str__(self):
        return str(self.value)
        
    def get_commented_string(self):
        s = str(self.value)
        c = [self for k in range(len(s))]
        return s, c
    
    def is_numeric(self):
        return True