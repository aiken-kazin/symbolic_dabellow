#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  1 15:40:24 2023

@author: dabelow
"""

class ActionMonitor():
    def __init__(self,
                 name):
        self.name = name
        
    def analyze(self, **kwargs):
        raise RuntimeError("Abstract action monitor does not support method 'analyze'")
        
    def is_monitored_action(self, action):
        raise RuntimeError("Abstract action monitor does not support method 'is_monitored_action'")

class StatusActionMonitor(ActionMonitor):
    def __init__(self,
                 target_action,
                 status_ids):
        ActionMonitor.__init__(self, "status-monitor")
        self.target_action = target_action
        self.status_ids = status_ids
        
        self.status_counters = {'': 0}
        for id in self.status_ids:
            self.status_counters[id] = 0
        
    def analyze(self, **kwargs):
        # overrides ActionMonitor.analyze
        status = kwargs['status']
        if status in self.status_ids:
            self.status_counters[status] += 1
        else:
            self.status_counters[''] += 1
            
    def is_monitored_action(self, action):
        # overrides ActionMonitor.is_monitored_action
        return action == self.target_action

class TransitionMonitor():
    def __init__(self,
                 state_tensor,
                 action_index,
                 reward = 0):
        self.state_tensor = state_tensor
        self.action_index = action_index
        self.reward = reward
        self.t_history = []
        self.q_history = []
        
    def __str__(self):
        return f"TransitionMonitor(action={self.action_index}, reward={self.reward}, history={len(self.t_history)})"
        
    def get_record(self, index):
        return self.t_history[index], self.q_history[index]
        
    def push_record(self, t, q):
        self.t_history.append(t)
        self.q_history.append(q)
# END class TransitionMonitor

class SingularTransitionMonitor(TransitionMonitor):
    def __init__(self,
                 state_tensor,
                 action_index,
                 is_critical,
                 reward = 0):
        TransitionMonitor.__init__(
            self,
            state_tensor = state_tensor,
            action_index = action_index,
            reward = reward
        )
        
        self.is_critical = is_critical
        
    def __str__(self):
        return f"SingularTransitionMonitor(action={self.action_index}, reward={self.reward}, history={len(self.t_history)}, critical?={self.is_critical})"
# END class SingularTransitionMonitor
