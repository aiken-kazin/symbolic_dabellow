#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar  1 15:36:34 2022

@author: dabelow
"""

import math

class Schedule():
    def __init__(self,
                 name,
                 func):
        self.name = name
        self.func = func
        
    def __call__(self, t):
        return self.func(t)
    
    def __str__(self):
        return self.name
    
    def create_exponential(decay_time, to_value = 0, from_value = 1, time_scale = 1, show_time_scale = True):
        decay_time = float(decay_time)
        to_value = float(to_value)
        from_value = float(from_value)
        time_scale = float(time_scale)
        show_time_scale = bool(show_time_scale)
        
        scheduleId = f"exp,{decay_time/time_scale}"
        if to_value != 0 or from_value != 1 or (show_time_scale and time_scale != 1):
            scheduleId += f",{to_value}"
        if from_value != 1 or (show_time_scale and time_scale != 1):
            scheduleId += f",{from_value}"
        if show_time_scale and time_scale != 1:
            scheduleId += f",{time_scale}"
            
        return Schedule(
            name = scheduleId,
            func = lambda t: (from_value - to_value) \
                        * math.exp(-t / decay_time) \
                            + to_value
            )
    
    def create_from_specs(funcId, *args):
        #print(f"func id type: {type(funcId)}")
        if isinstance(funcId, int) or isinstance(funcId, float):
            return Schedule(f"const,{funcId}", lambda t: funcId)
        
        try:
            # check if function id represents number
            const = float(funcId)
            return Schedule(f"const,{const}", lambda t: float(const))
        except ValueError:
            # conversion failed, interpret as function name
            pass
        
        if funcId == "exp":
            return Schedule.create_exponential(*args)
        elif funcId == "const":
            return Schedule(f"const,{args[0]}", lambda t: float(args[0]))
        else:
            raise TypeError(f"Unknown schedule function '{funcId}'.")