#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 12 16:08:37 2022

@author: dabelow
"""

import sys

from collections import namedtuple
import sympy

import numpy as np
import torch

from rlenv.actions import Abort, ApplyOnEquation, ApplyOnStack, PushTerm, PushConstant

SolutionPattern = namedtuple('SolutionPattern',
                             ('is_applicable', # check if pattern can be applied to equation
                              'actions') # sequence of actions to simplify the pattern
                            )

def sp_lin_rhs_var_q(eqn, variable = 'x'):
    rhsStr, rhsCom = eqn.strcode_RHS()
    return (rhsStr == variable)
sp_lin_rhs_var_a = [
        PushTerm(0),
        PushConstant(-1),
        ApplyOnStack('*'),
        ApplyOnEquation('+')
    ]
sp_lin_rhs_var = SolutionPattern(sp_lin_rhs_var_q,
                                 sp_lin_rhs_var_a)

def sp_lin_rhs_mul_num_var_q(eqn, variable = 'x'):
    rhsStr, rhsCom = eqn.strcode_RHS()
    return len(rhsCom) == 3 \
        and rhsCom[0].arguments.is_number \
        and rhsCom[1].operator == sympy.core.mul.Mul \
        and str(rhsCom[2].arguments) == variable
sp_lin_rhs_mul_num_var_a = [
        PushTerm(1),
        PushConstant(-1),
        ApplyOnStack('*'),
        ApplyOnEquation('+')
    ]
sp_lin_rhs_mul_num_var = SolutionPattern(sp_lin_rhs_mul_num_var_q,
                                 sp_lin_rhs_mul_num_var_a)

def sp_lin_rhs_add_num_var_q(eqn, variable = 'x'):
    rhsStr, rhsCom = eqn.strcode_RHS()
    return len(rhsCom) == 3 \
        and rhsCom[0].arguments.is_number \
        and rhsCom[1].operator == sympy.core.add.Add \
        and str(rhsCom[2].arguments) == variable
sp_lin_rhs_add_num_var_a = [
        PushTerm(2),
        PushConstant(-1),
        ApplyOnStack('*'),
        ApplyOnEquation('+')
    ]
sp_lin_rhs_add_num_var = SolutionPattern(sp_lin_rhs_add_num_var_q,
                                         sp_lin_rhs_add_num_var_a)

def sp_lin_rhs_add_num_mul_num_var_q(eqn, variable = 'x'):
    rhsStr, rhsCom = eqn.strcode_RHS()
    # print(f"RHS compare: '{rhsStr}'")
    # for k, c in enumerate(rhsCom):
    #     print(f"    [{k:2}] {c} [{c.operator} on {c.arguments} of {type(c.arguments)}]")
        
    # print(f"assertion 1: {len(rhsCom) == 5}")
    # print(f"assertion 2: {isinstance(rhsCom[0].arguments, sympy.core.numbers.Number)}")
    # print(f"assertion 3: {rhsCom[1].operator == sympy.core.add.Add}")
    # print(f"assertion 4: {isinstance(rhsCom[2].arguments, sympy.core.numbers.Number)}")
    # print(f"assertion 5: {rhsCom[3].operator == sympy.core.mul.Mul}")
    # print(f"assertion 6: {str(rhsCom[4].arguments) == variable}")
        
    return len(rhsCom) == 5 \
        and rhsCom[0].arguments.is_number \
        and rhsCom[1].operator == sympy.core.add.Add \
        and rhsCom[2].arguments.is_number \
        and rhsCom[3].operator == sympy.core.mul.Mul \
        and str(rhsCom[4].arguments) == variable
sp_lin_rhs_add_num_mul_num_var_a = [
        PushTerm(3),
        PushConstant(-1),
        ApplyOnStack('*'),
        ApplyOnEquation('+')
    ]
sp_lin_rhs_add_num_mul_num_var = SolutionPattern(sp_lin_rhs_add_num_mul_num_var_q,
                                                 sp_lin_rhs_add_num_mul_num_var_a)

def sp_lin_lhs_num_rhs_num_q(eqn, variable = 'x'):
    lhsStr, lhsCom = eqn.strcode_LHS()
    rhsStr, rhsCom = eqn.strcode_RHS()
    return len(lhsCom) == 1 and len(rhsCom) == 1 \
        and lhsCom[0].arguments.is_number \
        and rhsCom[0].arguments.is_number
sp_lin_lhs_num_rhs_num_a = [
        Abort()
    ]
sp_lin_lhs_num_rhs_num = SolutionPattern(sp_lin_lhs_num_rhs_num_q,
                                         sp_lin_lhs_num_rhs_num_a)

def sp_lin_lhs_add_num_var_rhs_num_q(eqn, variable = 'x'):
    lhsStr, lhsCom = eqn.strcode_LHS()
    rhsStr, rhsCom = eqn.strcode_RHS()
    return len(rhsCom) == 1 and rhsCom[0].arguments.is_number \
        and len(lhsCom) == 3 \
        and lhsCom[0].arguments.is_number \
        and lhsCom[1].operator == sympy.core.add.Add \
        and str(lhsCom[2].arguments) == variable
sp_lin_lhs_add_num_var_rhs_num_a = [
        PushTerm(-3),
        PushConstant(-1),
        ApplyOnStack('*'),
        ApplyOnEquation('+')
    ]
sp_lin_lhs_add_num_var_rhs_num = SolutionPattern(sp_lin_lhs_add_num_var_rhs_num_q,
                                                 sp_lin_lhs_add_num_var_rhs_num_a)

def sp_lin_lhs_mul_num_var_rhs_num_q(eqn, variable = 'x'):
    lhsStr, lhsCom = eqn.strcode_LHS()
    rhsStr, rhsCom = eqn.strcode_RHS()
    return len(rhsCom) == 1 and rhsCom[0].arguments.is_number \
        and len(lhsCom) == 3 \
        and lhsCom[0].arguments.is_number \
        and lhsCom[1].operator == sympy.core.mul.Mul \
        and str(lhsCom[2].arguments) == variable
sp_lin_lhs_mul_num_var_rhs_num_a = [
        PushTerm(-3),
        PushConstant(-1),
        ApplyOnStack('^'),
        ApplyOnEquation('*')
    ]
sp_lin_lhs_mul_num_var_rhs_num = SolutionPattern(sp_lin_lhs_mul_num_var_rhs_num_q,
                                                 sp_lin_lhs_mul_num_var_rhs_num_a)

def sp_lin_lhs_add_num_mul_num_var_rhs_num_q(eqn, variable = 'x'):
    lhsStr, lhsCom = eqn.strcode_LHS()
    rhsStr, rhsCom = eqn.strcode_RHS()
    return len(rhsCom) == 1 and rhsCom[0].arguments.is_number \
        and len(lhsCom) == 5 \
        and lhsCom[0].arguments.is_number \
        and lhsCom[1].operator == sympy.core.add.Add \
        and lhsCom[2].arguments.is_number \
        and lhsCom[3].operator == sympy.core.mul.Mul \
        and str(lhsCom[4].arguments) == variable
sp_lin_lhs_add_num_mul_num_var_rhs_num_a = [
        PushTerm(-5),
        PushConstant(-1),
        ApplyOnStack('*'),
        ApplyOnEquation('+')
    ]
sp_lin_lhs_add_num_mul_num_var_rhs_num = SolutionPattern(sp_lin_lhs_add_num_mul_num_var_rhs_num_q,
                                                         sp_lin_lhs_add_num_mul_num_var_rhs_num_a)

SP_LIN = [
        sp_lin_rhs_var,
        sp_lin_rhs_mul_num_var,
        sp_lin_rhs_add_num_var,
        sp_lin_rhs_add_num_mul_num_var,
        sp_lin_lhs_num_rhs_num,
        sp_lin_lhs_add_num_var_rhs_num,
        sp_lin_lhs_mul_num_var_rhs_num,
        sp_lin_lhs_add_num_mul_num_var_rhs_num
    ]

class Supervisor():
    def __init__(self, name):
        self.name = name
    
    def get_next_action(environment):
        raise RuntimeError("Supervisor cannot provide the next action.")

class DumbSupervisor(Supervisor):
    def __init__(self,
                 action_index):
        Supervisor.__init__(self, 'dummy')
        
        self.action_index = action_index
    
    def get_next_action(self, env):
        # overrides Supervisor.get_next_action
        return self.action_index

class ComEquationSupervisor(Supervisor):
    def __init__(self,
                 name,
                 patterns):
        Supervisor.__init__(self, name)
        
        self.solution_patterns = patterns
        
        self.action_set = []
        self.action_offset = 0
        
    def get_next_action(self, env):
        # overrides Supervisor.get_next_action
        if self.action_offset < len(self.action_set) - 1:
            self.action_offset += 1
        else:
            self.action_set = []
            eqn = env.get_state()
            var = env.get_variable()
            for pattern in self.solution_patterns:
                if pattern.is_applicable(eqn, var):
                    self.action_set = pattern.actions
                    self.action_offset = 0
                    break
            if len(self.action_set) <= 0:
                raise RuntimeError(f"No matching solution pattern found for equation '{env.equation}'")
        return env.get_action_index(self.action_set[self.action_offset])
    
LINEAR_SUPERVISOR = ComEquationSupervisor(
        name = "comeqlin",
        patterns = SP_LIN
    )
    
class ComEquationSupervisor2(Supervisor):
    def __init__(self,
                 name):
        Supervisor.__init__(self, name)
    
    def get_next_action(self, env):
        eqn = env.get_state()
        var = env.get_variable()
        lhsStr, lhsCom = eqn.strcode_LHS()
        lhsSym = eqn.get_LHS()
        rhsStr, rhsCom = eqn.strcode_RHS()
        rhsSym = eqn.get_RHS()
        
        if rhsStr == f"#+#*{var}" or rhsStr == f"#*{var}" or rhsStr == f"#+{var}" or rhsStr == var:
            if rhsStr == var:
                targetIndex = 0
            else:
                targetIndex = 1
                
            if len(env.stack) >= 2:
                if env.stack[-1].to_sympy() == -1 and env.stack[-2].to_sympy() == rhsSym:
                    return env.get_action_index(ApplyOnStack('*'))
                if env.stack[-2].to_sympy() == -1 and env.stack[-1].to_sympy() == rhsSym:
                    return env.get_action_index(ApplyOnStack('*'))
                
            if len(env.stack) >= 1:
                if env.stack[-1].to_sympy() == -rhsSym:
                    return env.get_action_index(ApplyOnEquation('+'))
                if env.stack[-1].to_sympy() == rhsSym:
                    return env.get_action_index(PushConstant(-1))
                if env.stack[-1].to_sympy() == -1:
                    return env.get_action_index(PushTerm(targetIndex))
            
            return env.get_action_index(PushTerm(targetIndex))
        
        if rhsStr == "#":
            if lhsStr == f"#+#*{var}" or lhsStr == f"#+{var}":
                if lhsStr == f"#+#*{var}":
                    summandIndex = -5
                else:
                    summandIndex = -3
                    
                if len(env.stack) >= 2:
                    if env.stack[-1].to_sympy() == -1 and env.stack[-2].to_sympy() == eqn.get_term(summandIndex).to_sympy():
                        return env.get_action_index(ApplyOnStack('*'))
                    if env.stack[-2].to_sympy() == -1 and env.stack[-1].to_sympy() == eqn.get_term(summandIndex).to_sympy():
                        return env.get_action_index(ApplyOnStack('*'))
                
                if len(env.stack) >= 1:
                    if env.stack[-1].to_sympy() == -eqn.get_term(summandIndex).to_sympy():
                        return env.get_action_index(ApplyOnEquation('+'))
                    if env.stack[-1].to_sympy() == eqn.get_term(summandIndex).to_sympy():
                        return env.get_action_index(PushConstant(-1))
                    if env.stack[-1].to_sympy() == -1:
                        return env.get_action_index(PushTerm(summandIndex))
                    
                return env.get_action_index(PushTerm(summandIndex))
            
            if lhsStr == f"#*{var}":
                if len(env.stack) >= 2:
                    if env.stack[-1].to_sympy() == -1 and env.stack[-2].to_sympy() == eqn.get_term(-3).to_sympy():
                        return env.get_action_index(ApplyOnStack('^'))
                
                if len(env.stack) >= 1:
                    if env.stack[-1].to_sympy() == 1 / eqn.get_term(-3).to_sympy():
                        return env.get_action_index(ApplyOnEquation('*'))
                    if env.stack[-1].to_sympy() == eqn.get_term(-3).to_sympy():
                        return env.get_action_index(PushConstant(-1))
                
                return env.get_action_index(PushTerm(-3))
            
        raise RuntimeError(f"Unknown equation pattern: '{eqn}'.")
# END class ComEquationSupervisor2
        
class D2QNSupervisor(Supervisor):
    def __init__(self,
                 environment,
                 network,
                 device = None):
        Supervisor.__init__(self)
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
            
        self.sv_environment = environment
        self.sv_network = network.to(self.device)
        
    def get_next_action(self, environment):
        # copy state
        self.sv_environment.set_full_state(environment.get_full_state())
        # get state tensor from supervisor environment
        state = self.sv_environment.get_state_tensor()
        # evaluate Q values and determine preferred action
        with torch.no_grad():
            qValues = self.sv_network(state.unsqueeze(0))
            actionMask = torch.tensor(self.sv_environment.get_valid_action_mask(), dtype = torch.bool)
            availableActions = np.arange(self.sv_environment.get_num_action_codes())[actionMask.numpy()]
            svActionIndex = availableActions[ qValues[0, actionMask].argmax().item() ]
        # translate action index to target environment
        return environment.get_action_index(self.sv_environment.get_action(svActionIndex))
            
    