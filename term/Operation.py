#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 23 18:16:09 2021

@author: dabelow
"""

OPERATION_TYPE_PREFIX = -1
OPERATION_TYPE_INFIX = 0
OPERATION_TYPE_POSTFIX = 1

EVALUATE_SUCCESS = 0
EVALUATE_INCOMPLETE = 1
EVALUATE_ERROR = -1
EVALUATE_UNKNOWN_OPERATOR = -2

class Operation():
    def __init__(self,
                 symbol,
                 priority,
                 associative = False,
                 commutative = False,
                 display_type = OPERATION_TYPE_INFIX):
        self.symbol = symbol
        self.priority = priority
        self.display_type = display_type
        self.is_associative = associative
        self.is_commutative = commutative
        
    def __eq__(self, other):
        if other is None and self.symbol is None:
            return True
        
        if isinstance(other, Operation):
            return self.symbol == other.symbol
        elif isinstance(other, str):
            return self.symbol == other
        return False
    
    def __str__(self):
        return self.symbol
    
    def get_priority(op):
        if op is None:
            return 0
        else:
            return op.priority
    