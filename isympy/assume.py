#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 24 15:49:29 2022

@author: dabelow
"""

class Assumption:
    def __init__(self):
        pass
    
    def is_satisfied(self, variable, value):
        return False
    
class ExcludedValueAssumption(Assumption):
    """
        Assumption 'f(x) != c'
        for some expression f and constant c
    """
    def __init__(self,
                 expression,
                 constant):
        Assumption.__init__(self)
        
        self.expression = expression
        self.constant = constant
        
    def __eq__(self, other):
        if isinstance(other, ExcludedValueAssumption):
            return self.expression == other.expression and self.constant == other.constant
        return False
        
    def __str__(self):
        return f"{self.expression} != {self.constant}"
        
    def is_satisfied(self, variable, value):
        evalExpr = self.expression.subs(variable, value) - self.constant
        if evalExpr.is_real:
            return (evalExpr < 0 or evalExpr > 0)
        else:
            cmplxVal = complex(evalExpr)
            realPart = cmplxVal.real
            imagPart = cmplxVal.imag
            return (realPart < 0 or realPart > 0 or imagPart < 0 or imagPart > 0)