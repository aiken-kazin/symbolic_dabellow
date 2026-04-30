#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 23 16:33:11 2021

@author: dabelow
"""

import term
from term import Term

class Equation(Term):
    def __init__(self,
                 lhs,
                 rhs):
        Term.__init__(self,
                      term.OPERATION_EQUATION,
                      [lhs, rhs])
    
    def get_LHS(self):
        return self.operands[0]
    
    def get_RHS(self):
        return self.operands[1]