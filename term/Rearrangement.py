#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 24 09:42:27 2021

@author: dabelow
"""

REARRANGE_SUCCESS = 0
REARRANGE_ERROR = -1
REARRANGE_UNSUPPORTED = -2

class Rearrangement():
    def __init__(self,
                 name,
                 fapply,
                 supported_operations = None):
        self.name = name
        self.fapply = fapply
        self.supported_operations = supported_operations
        
    def is_supported(self, operation):
        if self.supported_operations is None:
            return True
        
        for suppop in self.supported_operations:
            if suppop == operation:
                return True
        return False