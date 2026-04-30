#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reinforcement-learning environments for game-like problems.
An environment manages the state of the game, provides a tensor representation of said state, carries out actions and returns rewards.
Actions are of type rlenv.actions.Action.

Created on Fri Dec 24 16:13:50 2021

@author: dabelow
"""

from collections import deque
import math
import copy

import numpy as np
import torch
import sympy
from sympy.core.numbers import Number

import isympy
from isympy import SYMPY_NEGATIVE_ONE
from isympy.transform import SUCCESS, ERROR, INVALID_TARGET, INVALID_OPERATION, UNSUPPORTED_OPERATION, STACK_OVERFLOW, STACK_UNDERFLOW, OUT_OF_SCOPE, EXCESSIVE_RESOURCES
from isympy.polish import polish_to_str
from isympy.comterm import ComTerm

import rlenv.actions

from dwutil.timing import time_limit
from dwutil.conversion import list_from_str


class Environment():
    def __init__(self,
                 size,
                 actions,
                 rewards,
                 check_operation_validity = True,
                 identifier = None,
                 dtype = torch.float32):
        self.size = size
        self.actions = actions
        self.rewards = rewards
        self.identifier = identifier
        if self.identifier is None:
            print(f"new unnamed environment")
        else:
            print(f"new environment: {self.identifier}")
        
        if self.rewards is None:
            self.rewards = {} 
        if not 'complete' in self.rewards:
            self.rewards['complete'] = 0
        if not 'out-of-bounds' in self.rewards:
            self.rewards['out-of-bounds'] = 0
        if not 'invalid-action' in self.rewards:
            self.rewards['invalid-action'] = 0
        self.check_operation_validity = check_operation_validity
        
        self.step_count = 0
        self.dtype = dtype
        
    def clone(self, num_copies = 1):
        return [copy.deepcopy(self) for k in range(num_copies)]
        
    def get_action(self, index):
        return self.actions[index]
    
    def get_action_index(self, targetAction):
        for actionIndex, action in enumerate(self.actions):
            if targetAction == action:
                return actionIndex
        print(f"Environment does not support action {targetAction}.")
        return -1 # action not supported
    
    def get_actions(self):
        return self.actions
    
    def get_assumptions(self):
        return [] # default: no assumptions made
    
    def get_full_state(self):
        return self.get_state()
    
    def get_num_actions(self):
        return len(self.actions)
    
    def get_num_action_codes(self):
        return len(self.actions)
    
    def get_num_branches(self):
        return 1
    
    def get_num_steps(self):
        return self.step_count
    
    def get_reward(self, status):
        if status in self.rewards:
            return self.rewards[status]
        return 0
    
    def get_size(self):
        return self.size
            
    def get_state(self):
        # should be overriden by specific environment implementation
        raise RuntimeError("Environment does not support state retrieval.")
    
    def get_state_dimensions(self):
        return self.size
    
    def get_state_tensor(self):
        # should be overriden by specific environment implementation
        raise RuntimeError("Environment does not support state matrices.")
        
    def get_task(self):
        # should be overriden by specific environment implementation
        raise RuntimeError("Environment does not support specifying a task.")
        
    def get_valid_action_mask(self):
        #print([action.can_do(self) for action in self.actions])
        #print(f"action mask: {[1 if action.can_do(self) else 0 for action in self.actions]}")
        return [1 if action.can_do(self) else 0 for action in self.actions]
    
    def is_bad(self):
        return False
        
    def is_finished(self):
        return False
    
    def is_indeterminate(self):
        return (self.get_num_branches() > 1)
    
    def reset_task(self):
        self.set_task(self.get_task())
    
    def select_branch(self, branch):
        # should be override by specific environment implementation
        raise RuntimeError("Environment does not support selecting a specific branch.")
    
    def set_full_state(self, specs):
        raise RuntimeError("Environment does not support setting the full state.")
    
    def set_task(self, task):
        # should be override by specific environment implementation
        raise RuntimeError("Environment does not support specifying a task.")
    
    def step(self, action_index):
        self.step_count += 1
        
        if 0 <= action_index and action_index < len(self.actions):
            status = self.actions[action_index].do(self)
            if status == SUCCESS:
                if self.is_finished():
                    #print(f"COMPLETE: reward={self.rewards['complete']}")
                    return 'complete'
                elif status == ERROR:
                    raise(RuntimeError("An unspecified error occurred when performing the selected action."))
            elif status < 0:
                return 'invalid-action'
            # default: no reward
            return 0
        else:
            raise IndexError(f"Invalid action selection ({action_index}): must be an integer between 0 and {len(self.actions) - 1} (incl.)")
# END class Environment

NUMBER_CODE_POSITION = 1
NUMBER_CODE_VALUE = 2
NUMBER_CODE_DIGITS = 4

SPECIAL_SYMBOL_NUMBER_POSITION = '#'
SPECIAL_SYMBOL_NUMBER_VALUE = '$'
SPECIAL_SYMBOL_CONSTANT_POSITION = '@'

class MathStackEnvironment(Environment):
    def __init__(self,
                 term_size,
                 stack_size,
                 actions,
                 rewards,
                 symbols = isympy.comterm.SYMBOLS,
                 number_code = NUMBER_CODE_VALUE,
                 number_base = 2,
                 number_scale = 1,
                 number_complex = False,
                 number_absmax = math.inf,
                 number_denominator_absmax = math.inf,
                 number_strlenmax = math.inf,
                 action_code_position = False,
                 dtype = torch.float32,
                 check_is_constant = None,
                 check_operation_validity = True,
                 identifier = None,
                 shuffle_terms = False,
                 processing_timeout = 0
                 ):
        Environment.__init__(self,
                             size = term_size,
                             actions = actions,
                             rewards = rewards,
                             check_operation_validity = check_operation_validity,
                             identifier = identifier,
                             dtype = dtype)
        
        print(f"term size: {self.get_size()}")
        
        self.stack = deque([], maxlen = stack_size)
        self.stack_mode_append = False
        #if stack_buffer is None:
        #    self.stack_buffer = self.size
        #else:
        #    self.stack_buffer = stack_buffer
        self._stack_clear()
        print(f"stack size: {self.stack.maxlen}")
        
        self.number_code = number_code
        self.number_base = number_base
        self.number_scale = number_scale
        self.number_complex = number_complex
        self.number_absmax = number_absmax
        self.number_denominator_absmax = number_denominator_absmax
        self.number_strlenmax = number_strlenmax
        
        
        self.processing_timeout = processing_timeout
        print(f"processing timeout: {self.processing_timeout}")
        self.check_is_constant = check_is_constant
        self.is_shuffling_terms = shuffle_terms
        
        if not 'stack-overflow' in self.rewards:
            self.rewards['stack-overflow'] = 0
        if not 'stack-penalty' in self.rewards:
            self.rewards['stack-penalty'] = 0
        if not 'assumptions-penalty' in self.rewards:
            self.rewards['assumptions-penalty'] = 0
        if not 'timeout' in self.rewards:
            self.rewards['timeout'] = 0
        
        # set up symbol table
        self.symbols = symbols
        
        if self.number_code & NUMBER_CODE_POSITION:
            self.symbols.append(isympy.comterm.NUMBER_SYMBOL)
        if self.number_code & NUMBER_CODE_VALUE:
            self.symbols.append(isympy.comterm.REAL_NUMVAL_SYMBOL)
            if self.number_complex:
                self.symbols.append(isympy.comterm.IMAG_NUMVAL_SYMBOL)
        if self.number_code & NUMBER_CODE_DIGITS:
            self.symbols.append('-')
            self.symbols.append('/')
            for k in range(self.number_base):
                self.symbols.append(str(k))
                
        if self.check_is_constant is not None:
            self.symbols.append(isympy.comterm.SYMBOL_SYMBOL)
        
        self.symbols_dict = {}
        for k, s in enumerate(self.symbols):
            self.symbols_dict[s] = k
        
        print(f"number of symbols: {len(self.symbols)}")
        print(f"{self.symbols}")
        
        # symbol shortcuts
        if isympy.comterm.SYMBOL_SYMBOL in self.symbols_dict:
            self.__symbol_col_symbol = self.symbols_dict[isympy.comterm.SYMBOL_SYMBOL]
        if isympy.comterm.NUMBER_SYMBOL in self.symbols_dict:
            self.__symbol_col_num = self.symbols_dict[isympy.comterm.NUMBER_SYMBOL]
        if isympy.comterm.REAL_NUMVAL_SYMBOL in self.symbols_dict:
            self.__symbol_col_num_real = self.symbols_dict[isympy.comterm.REAL_NUMVAL_SYMBOL]
        if isympy.comterm.IMAG_NUMVAL_SYMBOL in self.symbols_dict:
            self.__symbol_col_num_imag = self.symbols_dict[isympy.comterm.IMAG_NUMVAL_SYMBOL]
    
        print(f"number of actions: {len(self.actions)}")
        for actionIndex, action in enumerate(self.actions):
            print(f"{actionIndex:3}: {action}")
    
    def _get_state_index(self, term_index, term_offset, symbol_col):
        return (term_index, term_offset, symbol_col)
    
    def _encode_strcom(self, state, dim, string, com):
        """
            Encode the tensor representation of the comstring
            (string, com) in the specified dimension of the
            provided state.
        """
        #print(f"encode s='{string}':")
        #for k, c in enumerate(com):
        #    print(f"{k}: {c}")
        
        # cycle characters of input strcom
        for k, ch in enumerate(string):
            if ch == isympy.comterm.NUMBER_SYMBOL:
                # token is numerical value
                if self.number_code & NUMBER_CODE_POSITION:
                    state[self._get_state_index(dim, k, self.symbols_dict[ch])] = 1
                if self.number_code & NUMBER_CODE_VALUE:
                    if self.number_complex:
                        cmplxVal = complex(com[k].arguments)
                        realPart = torch.tensor(cmplxVal.real / self.number_scale, dtype = self.dtype)
                        imagPart = torch.tensor(cmplxVal.imag / self.number_scale, dtype = self.dtype)
                        
                        if not (torch.isfinite(realPart) and torch.isfinite(imagPart)):
                            self.bad_state = True
                            raise OverflowError(f"The number '{com[k]}' at offset {k} of state-tensor dimension {dim} cannot be represented as a {self.dtype} number.")
                        elif realPart.abs() > self.number_absmax or imagPart.abs() > self.number_absmax:
                            self.bad_state = True
                            raise OverflowError(f"The number '{com[k]}' at offset {k} of state-tensor dimension {dim} exceeds the environment's absolute-value cap {self.number_absmax * self.number_scale} for numbers.")
                        state[self._get_state_index(dim, k, self.__symbol_col_num_real)] = realPart
                        state[self._get_state_index(dim, k, self.__symbol_col_num_imag)] = imagPart
                    else: # (aka) not self.number_complex
                        val = torch.tensor(float(com[k].arguments) / self.number_scale, dtype = self.dtype)
                        if not torch.isfinite(val):
                            self.bad_state = True
                            raise OverflowError(f"The number '{com[k]}' at offset {k} of state-tensor dimension {dim} cannot be represented as a {self.dtype} number.")
                        elif val.abs() > self.number_absmax:
                            self.bad_state = True
                            raise OverflowError(f"The number '{com[k]}' at offset {k} of state-tensor dimension {dim} exceeds the environment's absolute-value cap {self.number_absmax * self.number_scale} for numbers.")
                        state[self._get_state_index(dim, k, self.__symbol_col_num_real)] = val
            elif ch == isympy.comterm.SYMBOL_SYMBOL:
                # token is symbolic
                symbolValue = str(com[k].arguments)
                if self.check_is_constant is not None and self.check_is_constant(symbolValue):
                    # token is constant
                    # representing a numerical value
                    state[dim, k, self.__symbol_col_symbol] = 1
                    if self.number_code & NUMBER_CODE_POSITION:
                        state[self._get_state_index(dim, k, self.__symbol_col_num)] = 1
                else:
                    # token is explicitly encoded symbol (variable)
                    state[self._get_state_index(dim, k, self.symbols_dict[symbolValue])] = 1
            else:
                # other token (to be taken literally)
                state[self._get_state_index(dim, k, self.symbols_dict[ch])] = 1
    
    def _stack_str(self):
        string = ""
        if self.stack_mode_append:
            string += "\n[ST*] (appending)"
        for stackIndex, stackEntry in enumerate(reversed(self.stack)):
            string += f"\n[ST{stackIndex+1}] {stackEntry}"
            string += f" [{len(stackEntry.strcom()[0])} / {self.size}]"
        
        for assumIndex, assumption in enumerate(self.assumptions):
            string += f"\n[AS{assumIndex+1}] {assumption}"
            
        return string
    
    def _stack_clear(self):
        self.stack.clear()
        self.stack_mode_append = False
        self.assumptions = []
    
    def add_assumptions(self, assumptions):
        for assumption in assumptions:
            try:
                if not assumption.is_satisfied(self.variable, sympy.core.numbers.Number(math.nan)):
                    if assumption not in self.assumptions:
                        self.assumptions.append(assumption)
            except:
                # exception in assumption check
                # usually means indeterminate form
                if assumption not in self.assumptions:
                    self.assumptions.append(assumption)
    
    def can_apply_on_stack(self, operatorInfo):
        if operatorInfo.alignment == 0:
            if len(self.stack) < 2:
                return False
            op2 = self.stack[-1].to_sympy(evaluate = True)
            op1 = self.stack[-2].to_sympy(evaluate = True)
            #print(f"op1={op1}, op2={op2}")
            return operatorInfo.is_valid_arguments([op1, op2])
        else:
            if len(self.stack) < 1:
                return False
            op = self.stack[-1].to_sympy(evaluate = True)
            return operatorInfo.is_valid_arguments([op])
    
    def apply_on_stack(self, operatorInfo):
        #print("[on stack] check validity", flush = True) # DEBUG
        if self.check_operation_validity and not self.can_apply_on_stack(operatorInfo):
            return INVALID_OPERATION
        
        if operatorInfo.alignment == 0:
            # infix operator, apply to top two arguments
            #print("[on stack] infix operator", flush = True) # DEBUG
            if len(self.stack) < 2:
                return STACK_UNDERFLOW
            stackPop2 = self.stack.pop()
            stackPop1 = self.stack.pop()
            #print("[on stack] convert args to sympy", flush = True) # DEBUG
            op2 = stackPop2.to_sympy(evaluate = True)
            op1 = stackPop1.to_sympy(evaluate = True)
            
            #print("[on stack] get assumptions", flush = True) # DEBUG
            self.add_assumptions(operatorInfo.get_operation_assumptions([op1, op2]))
            res = operatorInfo.sympy_func(op1, op2)
            if self.number_complex or self.check_is_constant is not None:
                #print("[on stack] advanced processing: expand", flush = True) # DEBUG
                # expand
                res = sympy.expand(res)
                if self.check_is_constant is not None:
                    #print("[on stack] advanced processing: cancel", flush = True) # DEBUG
                    res = sympy.cancel(res)
                    # without call to cancel,
                    # fails to simplify terms like
                    #   (-expr) * expr**(-1) -> -1
                    # with expr = a * c0 + b
                    
                    if not res.is_number:
                        #print("[on stack] advanced processing: alternative expand", flush = True) # DEBUG
                        altRes = sympy.expand((res**(-1)))**(-1)
                        # without this additional expansion,
                        # numerical overflows can occur because
                        # numeric numerators are not absorbed
                        # in mixed numeric and symbolic denominators
                        
                        # accept the version with the smaller ComTerm representation
                        if len(ComTerm.from_sympy(altRes)) < len(ComTerm.from_sympy(res)):
                            res = altRes
            # collect terms in variable
            #print("[on stack] collect in variable", flush = True) # DEBUG
            res = sympy.collect(res, self.variable)
            #print("[on stack] push result", flush = True) # DEBUG
            self.push_to_stack(ComTerm.from_sympy(res))
        else:
            # pre- or postfix operator, apply to top argument
            if len(self.stack) < 1:
                return STACK_UNDERFLOW
            stackPop = self.stack.pop()
            op = stackPop.to_sympy(evaluate = True)
            
            self.add_assumptions(operatorInfo.get_operation_assumptions(op))
            res = operatorInfo.sympy_func(op)
            
            self.push_to_stack(ComTerm.from_sympy(res))
            
        self.stack_mode_append = False
        return SUCCESS
    
    def get_assumptions(self):
        return self.assumptions
    
    def get_reward_status(self):
        # should be overridden by specific environment implementation
        raise RuntimeError("Math stack environment does not support reward status inquiries.")
    
    def get_stack_penalties(self):
        return self.rewards['stack-penalty'] * len(self.stack) / self.stack.maxlen + self.rewards['assumptions-penalty'] * len(self.assumptions)
    
    def get_stack_capacity(self):
        return self.stack.maxlen
    
    def get_stack_entry(self, index):
        if 0 <= index < len(self.stack):
            return self.stack[-1-index]
        else:
            return None
    
    def get_stack_size(self):
        return len(self.stack)
    
    def pop_from_stack(self):
        self.stack.pop()
        return SUCCESS
    
    def push_to_stack(self,
                      term,
                      appendToTop = False):
        if not isinstance(term, ComTerm):
            term = ComTerm.from_sympy(term)
        
        status = SUCCESS
        
        if self.number_strlenmax < math.inf:
            # replace all numbers whose string representation
            # exceeds the maximum length by floats
            term.limit_number_strlen(self.number_strlenmax)
        if self.number_denominator_absmax < math.inf:
            # replace all rationals whose denominator
            # exceeds the threshold by floats
            term.limit_rational_denominator(self.number_denominator_absmax)
            
        if term.operator is None and isinstance(term.arguments, Number):
            if term.arguments == SYMPY_NEGATIVE_ONE:
                if len(self.stack) >= self.stack.maxlen:
                    status = STACK_OVERFLOW
                self.stack.append(term)
                self.stack_mode_append = False
            elif appendToTop and self.stack_mode_append:
                self.stack.append(ComTerm.from_sympy(self.stack.pop().arguments * self.number_base + term.arguments))
            else:
                if len(self.stack) >= self.stack.maxlen:
                    status = STACK_OVERFLOW
                self.stack.append(term)
                self.stack_mode_append = appendToTop
        else:
            if self.is_shuffling_terms:
                term.shuffle()
                
            if len(self.stack) >= self.stack.maxlen:
                status = STACK_OVERFLOW
            self.stack.append(term)
            self.stack_mode_append = False
        return status
    
    def step(self, action_index): # overrides Environment.step
        if 0 <= action_index and action_index < len(self.actions):
            if self.processing_timeout > 0:
                try:
                    with time_limit(self.processing_timeout):
                        status = self.actions[action_index].do(self)
                except OverflowError:
                    self.bad_state = True
                    return 'numerical-overflow'
                except TimeoutError:
                    print(f"Action {self.actions[action_index]} exceeded allowed processing time of {self.processing_timeout} sec.")
                    self.bad_state = True
                    return 'timeout'
                
            else:
                try:
                    status = self.actions[action_index].do(self)
                except OverflowError:
                    self.bad_state = True
                    return 'numerical-overflow'
            
            if status == ERROR:
                raise(RuntimeError("An unspecified error occurred when performing the selected action."))
            #elif status == INVALID_TARGET or status == INVALID_OPERATION or status == UNSUPPORTED_OPERATION:
            elif status == STACK_OVERFLOW:
                return 'stack-overflow'
            elif status < 0:
                return 'invalid-action'
            # default: no reward
            return self.get_reward_status()
        else:
            raise IndexError(f"Invalid action selection ({action_index}): must be an integer between 0 and {len(self.actions) - 1} (incl.)")
# END class MathStackEnvironment

class EquationEnvironment(MathStackEnvironment):
    def __init__(self,
                 term_size, # size of the input tape for LHS, RHS, and stack
                 eqn,
                 actions,
                 rewards,
                 variable = 'x',
                 stack_size = 10,
                 #stack_buffer = None,
                 dtype = torch.float32,
                 symbols = isympy.comterm.SYMBOLS,
                 number_code = NUMBER_CODE_VALUE,
                 number_base = 2,
                 number_scale = 1,
                 number_complex = False,
                 number_absmax = math.inf,
                 number_denominator_absmax = math.inf,
                 number_strlenmax = math.inf,
                 action_code_position = False,
                 check_is_constant = None,
                 check_operation_validity = False, # overrides default value in MathStackEnvironment (= True),
                 identifier = None,
                 check_equation_domain = None,
                 assess_equation_complexity = None,
                 check_equation_finished = None,
                 shuffle_terms = False,
                 equation_force_cancel = False,
                 max_num_branches = math.inf,
                 processing_timeout = 0):
        MathStackEnvironment.__init__(self,
                                      term_size = term_size,
                                      stack_size = stack_size,
                                      actions = actions,
                                      rewards = rewards,
                                      symbols = [variable] + symbols,
                                      number_code = number_code,
                                      number_base = number_base,
                                      number_scale = number_scale,
                                      number_complex = number_complex,
                                      number_absmax = number_absmax,
                                      number_denominator_absmax = number_denominator_absmax,
                                      number_strlenmax = number_strlenmax,
                                      check_is_constant = check_is_constant,
                                      check_operation_validity = check_operation_validity,
                                      identifier = identifier,
                                      shuffle_terms = shuffle_terms,
                                      processing_timeout = processing_timeout,
                                      dtype = dtype)
        
        self.assess_equation_complexity = assess_equation_complexity
        
        self.set_task(eqn)
        self.position = 0 # first symbol of RHS
        self.action_code_position = action_code_position
        self.variable = variable
        
        if not 'solved' in self.rewards:
            self.rewards['solved'] = self.rewards['complete']
        if not 'invalid-action' in self.rewards:
            self.rewards['invalid-action'] = 0
        if not 'numerical-overflow' in self.rewards:
            self.rewards['numerical-overflow'] = 0
        if not 'indeterminate' in self.rewards:
            self.rewards['indeterminate'] = 0
        if not 'invalid-domain' in self.rewards:
            self.rewards['invalid-domain'] = 0
        if not 'excessive-resources' in self.rewards:
            self.rewards['excessive-resources'] = 0
            
        self.check_equation_domain = check_equation_domain
        self.check_equation_finished = check_equation_finished
        
        if self.assess_equation_complexity:
            if not 'simplified' in self.rewards:
                self.rewards['simplified'] = 0
            
        self.equation_force_cancel = equation_force_cancel
        self.max_num_branches = max_num_branches
        if self.max_num_branches < math.inf:
            print(f"max. number of branches: {self.max_num_branches}")
        
    def __str__(self):
        if self.identifier is not None:
            string = f"{self.identifier}\n"
        else:
            string = ""
            
        try:
            string += f"[EQN] {self.equation.get_LHS_com()}={self.equation.get_RHS_com()}"
            string += f" [{len(self.equation.strcode_LHS()[0])}, {len(self.equation.strcode_RHS()[0])} / {self.size}]"
            
            string += self._stack_str()
            
            if self.bad_state:
                string += "\n[BAD]"
                
            return string
        except Exception as err:
            return f"WARNING Incomplete string representation of environment due to error: {err}\n---begin---\n{string}\n---end---"
    
    def can_apply_on_equation(self, operatorInfo, from_right = True):
        if operatorInfo.alignment == 0:
            if len(self.stack) < 1:
                return False
            check = operatorInfo.is_valid_transformation(self.stack[-1].to_sympy(evaluate = True), from_right)
            #print(f"check?={check}") #DEBUG
            return operatorInfo.is_valid_transformation(self.stack[-1].to_sympy(evaluate = True), from_right)
        else:
            return True
    
    def apply_on_equation(self, operatorInfo, from_right = True):
        lhsOp = self.equation.get_LHS()
        rhsOp = self.equation.get_RHS()
        
        #print("[on eqn] check validity", flush = True) # DEBUG
        if self.check_operation_validity and not self.can_apply_on_equation(operatorInfo, from_right):
            return INVALID_OPERATION
        
        if operatorInfo.alignment == 0:
            # infix operator
            if len(self.stack) < 1:
                return STACK_UNDERFLOW
            
            stackTop = self.stack.pop()
            #print("[on eqn] convert stack arg", flush = True) # DEBUG
            op = stackTop.to_sympy(evaluate = True)
        else:
            # pre- or postfix operator, no stack operand involved
            op = None
            
        self.stack_mode_append = False
        
        #print("[on eqn] get assumptions", flush = True) # DEBUG
        self.add_assumptions(operatorInfo.get_transformation_assumptions(lhsOp, rhsOp, op, from_right))
        
        numBranches = operatorInfo.get_num_transformation_branches(op, from_right)
        branchedEqnList = []
        #print(f"[on eqn] branches: {numBranches}", flush = True) # DEBUG
        if numBranches > self.max_num_branches:
            return EXCESSIVE_RESOURCES
        
        for branchIndex in range(numBranches):
            #print(f"[on eqn] process branch {branchIndex}", flush = True) # DEBUG
            newLHS, newRHS = operatorInfo.apply_transformation(lhsOp, rhsOp, op, from_right, branch = branchIndex)
            if self.number_complex or self.check_is_constant is not None:
                # expand (needed for complex or symbolic coefficients)
                #print("[on eqn] advanced processing: expand", flush = True) # DEBUG
                newLHS = sympy.expand(newLHS)
                newRHS = sympy.expand(newRHS)
                if self.check_is_constant is not None or self.equation_force_cancel:
                    #print("[on eqn] advanced processing: cancel", flush = True) # DEBUG
                    newLHS = sympy.cancel(newLHS)
                    newRHS = sympy.cancel(newRHS)
                    # without call to cancel,
                    # fails to simplify terms like
                    #   (-expr) * expr**(-1) -> -1
                    # with expr = a * c0 + b
                    
                    #if not newLHS.is_number:
                    #    altLHS = sympy.expand((newLHS**(-1)))**(-1)
                    #    
                    #    # accept the version with the smaller ComTerm representation
                    #    if len(ComTerm.from_sympy(altLHS)) < len(ComTerm.from_sympy(newLHS)):
                    #        newLHS = altLHS
                    #if not newRHS.is_number:
                    #    altRHS = sympy.expand((newRHS**(-1)))**(-1)
                    #    
                    #    # accept the version with the smaller ComTerm representation
                    #    if len(ComTerm.from_sympy(altRHS)) < len(ComTerm.from_sympy(newRHS)):
                    #        newRHS = altRHS
                    # without this additional expansion,
                    # numerical overflows can occur because
                    # numeric numerators are not absorbed
                    # in mixed numeric and symbolic denominators
            
            # collect terms in variable
            #print("[on eqn] collect terms in variable", flush = True) # DEBUG
            newLHS = sympy.collect(newLHS, self.variable)
            newRHS = sympy.collect(newRHS, self.variable)
            
            #print("[on eqn] create equation", flush = True) # DEBUG
            newEqn = type(self.equation)(newLHS, newRHS)
            if self.number_strlenmax < math.inf:
                # replace numbers whose string representation
                # exceeds the maximum length by floats
                #print("[on eqn] float-convert long numeric values", flush = True) # DEBUG
                newEqn.get_LHS_com().limit_number_strlen(self.number_strlenmax)
                newEqn.get_RHS_com().limit_number_strlen(self.number_strlenmax)
            if self.number_denominator_absmax < math.inf:
                # replace all rationals whose denominator
                # exceeds the threshold by floats
                #print("[on eqn] float-convert large rationals", flush = True) # DEBUG
                newEqn.get_LHS_com().limit_rational_denominator(self.number_denominator_absmax)
                newEqn.get_RHS_com().limit_rational_denominator(self.number_denominator_absmax)
            
            if self.is_shuffling_terms:
                #print("[on eqn] shuffle terms", flush = True) # DEBUG
                newEqn.shuffle()
                
            branchedEqnList.append(newEqn)
            
        if numBranches == 1:
            # single branch, update current state
            self.equation = branchedEqnList[0]
            
            if self.assess_equation_complexity:
                #print("[on eqn] check complexity", flush = True) # DEBUG
                self.equation_complexity_old = self.equation_complexity_new
                self.equation_complexity_new = self.assess_equation_complexity(self.equation)
                
            if self.check_equation_domain:
                # check if equation is in the domain of interest
                #print("[on eqn] check domain", flush = True) # DEBUG
                if not self.check_equation_domain(self.equation):
                    return OUT_OF_SCOPE
        else:
            # multiple branches,
            # go into indeterminate state and require
            # selection of branch to proceed
            self.equation = branchedEqnList
        
        return SUCCESS
    
    def get_io_translator(self, other):
        # translate the input and output indices
        # from the other environment to this environment
        #
        # term levels:
        #    0: LHS, 1: RHS, 2...: stack
        newNumTermLevels, newTermSize, newNumSymbols = self.get_state_dimensions()
        oldNumTermLevels, oldTermSize, oldNumSymbols = other.get_state_dimensions()
        #print(f"new state dimensions: {self.get_state_dimensions()}")
        #print(f"old state dimensions: {other.get_state_dimensions()}")
        
        def old_in_index(newIndex):
            newSymbolIndex = newIndex % newNumSymbols
            newIndex //= newNumSymbols
            newTermOffset = newIndex % newTermSize
            newIndex //= newTermSize
            newTermLevel = newIndex % newNumTermLevels
            
            if newTermLevel < oldNumTermLevels:
                oldTermLevel = newTermLevel
            else:
                # new stack position exceeds old stack capacity
                return -1
            
            
            if newTermOffset < oldTermSize:
                oldTermOffset = newTermOffset
            else:
                # new term offset exceeds maximal
                # term size of old environment
                return -1
            
            newSymbol = self.symbols[newSymbolIndex]
            if newSymbol in other.symbols_dict:
                oldSymbolIndex = other.symbols_dict[newSymbol]
            else:
                # new symbol is not in old alphabet
                return -1
            
            return oldTermLevel * oldTermSize * oldNumSymbols + oldTermOffset * oldNumSymbols + oldSymbolIndex
        
        def old_out_index(newIndex):
            newAction = self.actions[newIndex]
            try:
                oldIndex = other.actions.index(newAction)
                return oldIndex
            except ValueError:
                return -1
        
        return old_in_index, old_out_index
    
    def get_state_dimensions(self): # overrides Environment.get_state_dimensions
        #return (2*self.size + self.stack.maxlen * self.stack_buffer, len(self.symbols))
        return (2 + self.stack.maxlen, self.size, len(self.symbols))
    
    def get_num_action_codes(self): # overrides Environment.get_num_action_codes
        #print(f"position code? {self.action_code_position}")
        #print(f"num actions: {len(self.actions)}")
        if self.action_code_position:
            return 2 * self.size * len(self.actions)
        else:
            return len(self.actions)
    
    def get_num_branches(self): # overrides Environment.get_num_branches
        if isinstance(self.equation, list):
            return len(self.equation)
        else:
            return 1
    
    def get_position(self):
        return self.position
    
    def get_reward(self, status): # overrides Environment.get_reward
        if status == 'solved':
            return self.rewards['solved'] - self.get_stack_penalties()
        elif status == 'complete':
            return self.rewards['complete'] - self.get_stack_penalties()
        elif status in self.rewards:
            if status == "simplified":
                print(f"collecting simplification reward: {self.rewards[status]}")
            return self.rewards[status]
        
        if 'term-size-penalty' in self.rewards:
            lhsStr, _ = self.equation.strcode_LHS()
            rhsStr, _ = self.equation.strcode_RHS()
            return -math.sqrt(len(lhsStr) + len(rhsStr)) * self.rewards['term-size-penalty']
        
        # default
        return 0
        
    def get_reward_status(self): # overrides MathStackEnvironment.get_reward_status
        if self.is_indeterminate():
            return 'indeterminate'
        if self.is_solved():
            # equation solved
            return 'solved'
        elif self.is_finished():
            return 'complete'
        
        if self.assess_equation_complexity and self.equation_complexity_new < self.equation_complexity_old:
            print("noticed equation simplification")
            print(f"{self}")
            #input("Press ENTER to continue ...")
            return 'simplified'
        
        # debugging output
        # if self.assess_equation_complexity:
        #     if self.equation_complexity_new < self.equation_complexity_old:
        #         print(f"complexity decreased from {self.equation_complexity_old} to {self.equation_complexity_new}")
        #     elif self.equation_complexity_new > self.equation_complexity_old:
        #             print(f"complexity increased from {self.equation_complexity_old} to {self.equation_complexity_new}")
        #     else:
        #         print(f"complexity unchanged at {self.equation_complexity_new}")
            
        # default: no reward
        return None
    
    def get_state(self): # overrides Environment.get_state
        return self.equation
    
    def get_full_state(self): # overrides Environment.get_full_state
        specs = {
                'task': self.get_task(),
                'equation': self.get_state(),
                'stack': self.get_stack(),
                'assumptions': self.get_assumptions()
            }
        return specs
    
    def set_full_state(self, specs): # overrides Environment.set_full_state
        self.set_task(specs['task'])
        self.equation = copy.copy(specs['equation'])
        for term in specs['stack']:
            self.push_to_stack(term)
        self.add_assumptions(specs['assumptions'])
    
    def get_state_tensor(self): # overrides Environment.get_state_tensor
        """
        Get the matrix representation of the current state,
        i.e., the (2*S + K*B) x D encoding of the environment.
        The first 2*S entries correspond to the left- and
        right-hand side of the equation, centered at equality sign.
        The remaining K*B entries are the terms on the stack.
        Here S is the
        tape size (maximal string length for either
        side of the equation) and D is the number of
        symbols (operations and values). The (s, d) entry is 1
        if the tape at position s carries the d-th symbol
        and 0 (= empty cell) otherwise.
        
        Raises
        ------
        IndexError
            if the string representation exceeds the tape size

        Returns
        -------
        state : torch.tensor.Tensor
            A tensor representing the current state as a matrix.

        """
        # create empty tensor
        state = torch.zeros(self.get_state_dimensions())
        # TODO: allow history?
        
        lhsStr, lhsCode = self.equation.strcode_LHS() 
        if len(lhsStr) > self.size:
            self.bad_state = True
            raise IndexError(f"The length ({len(lhsStr)}) of the string representation of the left-hand side '{lhsStr}' exceeds the environment's tape capacity ({self.size}).")
        rhsStr, rhsCode = self.equation.strcode_RHS()
        if len(rhsStr) > self.size:
            self.bad_state = True
            raise IndexError(f"The length ({len(rhsStr)}) of the string representation of the right-hand side '{rhsStr}' exceeds the environment's tape capacity ({self.size}).")
        
        # encode equation (1-hot, except numbers if digits not resolved)
        self._encode_strcom(state, 0, lhsStr, lhsCode)
        self._encode_strcom(state, 1, rhsStr, rhsCode)
        
        # encode stack (1-hot, except numbers if digits not resolved)
        for stackIndex, stackEntry in enumerate(reversed(self.stack)):
            entryStr, entryCode = stackEntry.strcom()
            if len(entryStr) > self.size:
                self.bad_state = True
                raise IndexError(f"The length ({len(entryStr)} of the string representation of stack entry {stackIndex + 1} exceeds the environment's stack buffer capacity ({self.size}).")
            self._encode_strcom(state, 2 + stackIndex, entryStr, entryCode)
        
        #print(f"state={state}")
        
        return state
    
    def get_symbols(self):
        return self.symbols
    
    def get_task(self): # overrides Environment.get_task
        return self.original_equation
    
    def get_variable(self):
        return self.variable
    
    def is_bad(self): # overrides Environment.is_bad
        return self.bad_state
    
    def is_finished(self): # overrides Environment.is_finished
        # NOTE:
        #    "finished" means that one (or more) of the following
        #    criteria are satisfied:
        #      (a) the equation cannot be simplified further, either because it is in the form "x=<number>" or because it is ill-conditioned;
        #      (b) a user-specified finished completeness condition is satisfied
        if isinstance(self.equation, isympy.eqns.ComEquation):
            if self.equation.is_solved(self.variable) or self.equation.is_ill_conditioned(self.variable):
                return True
            elif self.check_equation_finished and self.check_equation_finished(self.equation):
                return True
        return False
    
    def is_solved(self):
        # NOTE:
        #    "solved" means that the equation has been brought into the form "x=<number>" AND the solution does not violate any of the assumptions collected during the transformation process (indeterminate assumptions depending on other symbolic constants are okay)
        return self.equation.is_solved(self.variable, self.assumptions)
    
    def move_cursor(self, steps):
        """
        Move the cursor by the specified number of steps.
        Note that this may place the cursor out of bounds;
        when called by an action within the step() function,
        this will produce an 'out-of-bounds' reward and will
        reset the cursor to the closest position in bounds
        (i.e., left or right boundary).
        
        NOTE: This action is deprecated in the present
            state/action representation.

        Parameters
        ----------
        steps : int
            number of steps by which the cursor should be moved
            (negative: to the left; positive: to the right)

        Returns
        -------
        int
            SUCCESS

        """
        self.position += steps
        return SUCCESS
    
    def report_invalid_equation(self):
        self.bad_state = True
        return SUCCESS
    
    def can_rewrite_equation(self, target):
        if target is None or target == "lhs" or target == "rhs":
            return True
        if isinstance(target, int) and -len(self.equation.get_LHS_com()) <= target < len(self.equation.get_RHS_com()):
            return True
        return False
    
    def rewrite_equation(self, ftransform, target = None):
        if target is None:
            # transform left- and right-hand sides
            newLHS = ftransform(self.equation.get_LHS())
            newRHS = ftransform(self.equation.get_RHS())
            self.equation = type(self.equation)(newLHS, newRHS)
        elif target == "lhs":
            # transform left-hand side
            self.equation.set_LHS(ftransform(self.equation.get_LHS()))
        elif target == "rhs":
            self.equation.set_RHS(ftransform(self.equation.get_RHS()))
        elif isinstance(target, int):
            if self.check_operation_validity and not self.can_rewrite_equation(target):
                return INVALID_OPERATION
            # see also isympy.transform._rearrange_term(...)
            
            # extract term from the equation
            term = self.equation.get_term(target)
            # perform transformation in SymPy
            newTermSympy = ftransform(term.to_sympy(evaluate = True))
            # feed transformed term back into the equation
            if term.parent is None:
                # top-level expression
                if target < 0:
                    # left-hand side
                    self.equation.set_LHS(newTermSympy)
                else:
                    # right-hand side
                    self.equation.set_RHS(newTermSympy)
            else:
                newTerm = ComTerm.from_sympy(newTermSympy)
                newTerm.parent = term.parent
                newTerm.parent_index = term.parent_index
                term.parent.arguments[term.parent_index] = newTerm
        else:
            return INVALID_OPERATION
        
        return SUCCESS
    
    def select_branch(self, branch):
        if isinstance(self.equation, list) and 0 <= branch and branch < len(self.equation):
            self.equation = self.equation[branch]
            
            if self.assess_equation_complexity:
                self.equation_complexity_old = self.equation_complexity_new
                self.equation_complexity_new = self.assess_equation_complexity(self.equation)
                
            if self.check_equation_domain:
                # check if selected branch is in the
                # domain of interest
                if not self.check_equation_domain(self.equation):
                    self.bad_state = True
                    return 'invalid-domain'
                
            return self.get_reward_status()
        else:
            if isinstance(self.equation, list):
                raise RuntimeError(f"Invalid branch specification '{branch}': expected index of one of {len(self.equation)} branches.")
            else:
                raise RuntimeError("Cannot select branch: Environment is not in an indeterminate state.")
    
    def set_stack_entry(self, index, sympy_term):
        if isinstance(sympy_term, str):
            if sympy_term == '':
                sympy_term = None
            else:
                sympy_term = sympy.sympify(sympy_term)    
        
        if 0 <= index < len(self.stack):
            if sympy_term is None:
                # remove entry at index
                del self.stack[-1-index]
            else:
                self.stack[-1-index] = ComTerm.from_sympy(sympy_term)
        elif index == len(self.stack):
            self.stack.appendleft(ComTerm.from_sympy(sympy_term))
        else:
            raise IndexError(f"Cannot modify stack at index {index}: Current size is {len(self.stack)}.")
        
    def set_task(self, eqn): # overrides Environment.set_task
        self.equation = copy.copy(eqn)
        if self.number_strlenmax < math.inf:
            # replace numbers whose string representation
            # exceeds the maximum length by floats
            self.equation.get_LHS_com().limit_number_strlen(self.number_strlenmax)
            self.equation.get_RHS_com().limit_number_strlen(self.number_strlenmax)
        if self.number_denominator_absmax < math.inf:
            # replace all rationals whose denominator
            # exceeds the threshold by floats
            self.equation.get_LHS_com().limit_rational_denominator(self.number_denominator_absmax)
            self.equation.get_RHS_com().limit_rational_denominator(self.number_denominator_absmax)
             
        self.original_equation = eqn
        self._stack_clear()
        self.bad_state = False
        self.step_count = 0
        
        if self.assess_equation_complexity:
            self.equation_complexity_new = self.assess_equation_complexity(self.equation)
            self.equation_complexity_old = self.equation_complexity_new
    
    def step(self, action, position_code = False): # overrides MathStackEnvironment.step
        """
        Perform one step in the environment by carrying out
        the selected action and receiving the associated reward.

        Parameters
        ----------
        action : int or (int, int)
            index of the selected action
            or position + index of the selected action

        Returns
        -------
        float
            the generated reward

        """
        self.step_count += 1
        
        if position_code:
            if isinstance(action, int):
                # single index action code
                offset, action_index = divmod(action, self.get_num_actions())
                self.position = offset - self.size
            else:
                action_index = action[0]
                self.position = action[1]
        else:
            action_index = action
            
        if self.assess_equation_complexity:
            self.equation_complexity_old = self.equation_complexity_new
            
        if 0 <= action_index and action_index < len(self.actions):
            if self.processing_timeout > 0:
                try:
                    with time_limit(self.processing_timeout):
                        status = self.actions[action_index].do(self)
                except OverflowError:
                    self.bad_state = True
                    return 'numerical-overflow'
                except (ValueError, RecursionError, RuntimeError) as err:
                    # typically an internal SymPy error
                    self.bad_state = True
                    print(f"ERROR Internal processing error in carrying out action {self.actions[action_index]}: {err}")
                    return 'runtime-error'
                except TimeoutError:
                    print(f"Action {self.actions[action_index]} exceeded allowed processing time of {self.processing_timeout} sec.")
                    self.bad_state = True
                    return 'timeout'
                
            else:
                try:
                    status = self.actions[action_index].do(self)
                except OverflowError:
                    self.bad_state = True
                    return 'numerical-overflow'
            
            if status == ERROR:
                raise(RuntimeError("An unspecified error occurred when performing the selected action."))
            #elif status == INVALID_TARGET or status == INVALID_OPERATION or status == UNSUPPORTED_OPERATION:
            elif status == STACK_OVERFLOW:
                return 'stack-overflow'
            elif status == OUT_OF_SCOPE:
                self.bad_state = True
                return 'invalid-domain'
            elif status == EXCESSIVE_RESOURCES:
                self.bad_state = True
                return 'excessive-resources'
            elif status < 0:
                return 'invalid-action'
            # default:
            return self.get_reward_status()
        else:
            raise IndexError(f"Invalid action selection ({action_index}): must be an integer between 0 and {len(self.actions) - 1} (incl.)")
    
    def transform_equation(self, ftransform, target_position = None):
        """
        Apply the specified transformation acting on or
        involving the term at the cursor position to the
        equation.
        For possible transformations, see isympy.transform.

        Parameters
        ----------
        ftransform : function Equation x int -> int, Equation
            the transformation to be applied
        target_position : int or None
            the offset of the term to apply the transformation to
            or None if transformation is to act on current
            cursor position

        Returns
        -------
        int
            a status code indicating whether or not the
            transformation was successful

        """
        
        # note: negative offset transforms left-hand side,
        #     nonnegative offset transforms right-hand side
        #     of equatio
        if target_position is None:
            target_position = self.position
        status, self.equation = ftransform(self.equation, target_position)
        
        return status
# END class EquationEnvironment

class EquationGeneratorEnvironment(EquationEnvironment):
    def __init__(self,
                 term_size,
                 eqn,
                 actions,
                 rewards,
                 variable = 'x',
                 stack_size = 10,
                 dtype = torch.float32,
                 symbols = isympy.comterm.SYMBOLS,
                 number_code = NUMBER_CODE_VALUE,
                 number_base = 2,
                 number_scale = 1,
                 number_complex = False,
                 number_absmax = math.inf,
                 number_denominator_absmax = math.inf,
                 number_strlenmax = math.inf,
                 action_code_position = False,
                 check_is_constant = None,
                 check_operation_validity = False, # overrides default value in MathStackEnvironment (= True),
                 check_equation_domain = None,
                 assess_equation_complexity = None,
                 check_equation_finished = None,
                 shuffle_terms = False,
                 equation_force_cancel = False,
                 max_num_branches = math.inf,
                 identifier = None,
                 processing_timeout = 0,
                 submission_restrictions = []):
        EquationEnvironment.__init__(
                self,
                term_size = term_size,
                eqn = eqn,
                actions = actions + [rlenv.actions.Submit()],
                rewards = rewards,
                variable = variable,
                stack_size = stack_size,
                dtype = dtype,
                symbols = symbols,
                number_code = number_code,
                number_base = number_base,
                number_scale = number_scale,
                number_complex = number_complex,
                number_absmax = number_absmax,
                number_denominator_absmax = number_denominator_absmax,
                number_strlenmax = number_strlenmax,
                action_code_position = action_code_position,
                check_is_constant = check_is_constant,
                check_operation_validity = check_operation_validity,
                check_equation_domain = check_equation_domain,
                assess_equation_complexity = assess_equation_complexity,
                check_equation_finished = check_equation_finished,
                shuffle_terms = shuffle_terms,
                equation_force_cancel = equation_force_cancel,
                max_num_branches = max_num_branches,
                identifier = identifier,
                processing_timeout = processing_timeout
            )
        
        if not 'adversarial_step' in self.rewards:
            self.rewards['adversarial_step'] = 0
        if not 'adversarial_success' in self.rewards:
            self.rewards['adversarial_success'] = 0
        if not 'adversarial_fail' in self.rewards:
            self.rewards['adversarial_fail'] = 0
        
        self.submission_restrictions = []
        self.add_submission_restrictions(submission_restrictions)
        self.submitted = False
    
    def add_submission_restrictions(self, restrictions):
        if isinstance(restrictions, str):
            self.submission_restrictions += list_from_str(restrictions, sep = ',', omit_empty = True)
        else:
            self.submission_restrictions += restrictions
    
    def can_submit(self):
        if (not self.equation.is_solved(self.variable) and not self.equation.is_ill_conditioned(self.variable)):
            # check if any of the restrictions prevents submission
            for restriction in self.submission_restrictions:
                if restriction == "linear":
                    try:
                        if (self.equation.get_polynomial_degree(self.variable) > 1):
                            return False
                    except sympy.polys.polyerrors.PolynomialError:
                        # not a polynomial equation
                        return False
            # no conflicting restriction, allow submission
            return True
        else:
            return False
    
    def get_reward(self, status): # overrides EquationEnvironment.get_reward
        if status == 'adversarial_success' or status == 'adversarial_fail':
            return self.rewards[status] - self.get_stack_penalties()
        elif status == 'bad':
            return self.rewards['bad']
        else:
            return self.rewards['adversarial_step']
        
    def is_finished(self): # overrides EquationEnvironment.is_finished
        return self.submitted
    
    def is_solved(self): # overrides EquationEnvironment.is_solved
        return False
    
    def set_task(self, eqn): # overrides EquationEnvironment.set_task
        EquationEnvironment.set_task(self, eqn)
        self.submitted = False
        
    def submit(self):
        self.submitted = True
        return SUCCESS
    
# END class EquationGeneratorEnvironment

class IntegrationEnvironment(MathStackEnvironment):
    def __init__(self,
                 term_size,
                 target_derivative,
                 actions,
                 rewards,
                 variable = 'x',
                 taylor_point = 0,
                 taylor_order = 10,
                 taylor_threshold = 1.0e-12,
                 stack_size = 10,
                 dtype = torch.float32,
                 symbols = isympy.comterm.SYMBOLS,
                 number_code = NUMBER_CODE_VALUE,
                 number_base = 2,
                 number_scale = 1,
                 number_complex = False,
                 number_absmax = math.inf,
                 number_denominator_absmax = math.inf,
                 number_strlenmax = math.inf,
                 check_is_constant = None,
                 check_operation_validity = True,
                 processing_timeout = 0):
        MathStackEnvironment.__init__(self,
                                      term_size = term_size,
                                      stack_size = stack_size,
                                      actions = actions,
                                      rewards = rewards,
                                      symbols = [variable] + symbols,
                                      number_code = number_code,
                                      number_base = number_base,
                                      number_scale = number_scale,
                                      number_complex = number_complex,
                                      number_absmax = number_absmax,
                                      number_denominator_absmax = number_denominator_absmax,
                                      number_strlenmax = math.inf,
                                      check_is_constant = check_is_constant,
                                      check_operation_validity = check_operation_validity,
                                      processing_timeout = processing_timeout,
                                      dtype = dtype)
        
        self.set_task(target_derivative)
        
        self.variable = variable
        if isinstance(self.variable, str):
            self.variable = sympy.core.symbol.Symbol(self.variable)
        self.taylor_point = taylor_point
        self.taylor_order = taylor_order
        self.taylor_threshold = taylor_threshold
        
        if not 'complete' in self.rewards:
            self.rewards['complete'] = 0
        if not 'symbolic-complete' in self.rewards:
            self.rewards['symbolic-complete'] = self.rewards['complete']
        if not 'taylor-complete' in self.rewards:
            self.rewards['taylor-complete'] = self.rewards['complete']
        if not 'invalid-action' in self.rewards:
            self.rewards['invalid-action'] = 0
        if not 'numerical-overflow' in self.rewards:
            self.rewards['numerical-overflow'] = 0
       
    def __str__(self):
        string = f"[TGD] {self.integral_state.get_target()}"
        string += f"\n[GSD] {sympy.simplify(self.integral_state.get_guess().diff(self.variable))}"
        string += f"\n[GSS] {self.integral_state.get_guess_com()}"
        
        string += self._stack_str()
        
        try:
            taylorDiff = self.get_taylor_differences()
            string += f"\n[TDF] {taylorDiff}"
        except OverflowError:
            string += "\n[TDF] inf"
        except RuntimeError:
            string += "\n[TDF] n/a"
        
        if self.bad_state:
            string += "\n[BAD]"
            
        return string
    
    def can_apply_on_guess(self, operatorInfo, from_right = True):
        if operatorInfo.alignment == 0:
            if len(self.stack) < 1:
                return False
            if from_right:
                op1 = self.integral_state.get_guess()
                op2 = self.stack[-1].to_sympy(evaluate = True)
            else:
                op2 = self.integral_state.get_guess()
                op1 = self.stack[-1].to_sympy(evaluate = True)
            return operatorInfo.is_valid_arguments([op1, op2])
        else:
            return operatorInfo.is_valid_arguments([self.integral_state.get_guess()])
        
    def apply_on_guess(self, operatorInfo, from_right = True):
        if self.check_operation_validity and not self.can_apply_on_guess(operatorInfo, from_right):
            return INVALID_OPERATION
        
        if operatorInfo.alignment == 0:
            # infix operator
            # takes argument from stack
            if len(self.stack) < 1:
                return STACK_UNDERFLOW
            stackPop = self.stack.pop()
            op = stackPop.to_sympy(evaluate = True)
            
            if from_right:
                op1 = self.integral_state.get_guess()
                op2 = op
            else:
                op1 = op
                op2 = self.integral_state.get_guess()
            
            self.add_assumptions(operatorInfo.get_operation_assumptions([op1, op2]))
            res = operatorInfo.sympy_func(op1, op2)
        else:
            # pre- or postfix operator
            op = self.integral_state.get_guess()
            self.add_assumptions(operatorInfo.get_operation_assumptions(op))
            res = operatorInfo.sympy_func(op)
        
        if self.number_complex:
            # expand
            res = sympy.expand(res)
        # collect terms in variable
        res = sympy.collect(res, self.variable)
        
        # update state
        self.integral_state.set_guess(res)
        
        if self.number_strlenmax < math.inf:
            self.integral_state.get_guessS_com().limit_number_strlen(self.number_strlenmax)
        if self.number_denominator_absmax < math.inf:
            self.integral_state.get_guess_com().limit_rational_denominator(self.number_denominator_absmax)
            
        self.stack_mode_append = False
        
        return SUCCESS
    
    def get_state_dimensions(self): # overrides Environment.get_state_dimensions
        return ((2 + self.stack.maxlen) * self.size * len(self.symbols) + self.taylor_order + 1)
    
    def get_reward(self, status): # overrides Environment.get_reward
        if status is None:
            return 0
        
        if status.endswith('complete'):
            return self.rewards[status] - self.get_stack_penalties()
        elif status in self.rewards:
            return self.rewards[status]
        else:
            return 0
    
    def get_reward_status(self): # overrides MathStackEnvironment.get_reward_status
        if self.is_solved_symbolically():
            # found exact symbolic derivative
            return 'symbolic-complete'
        elif self.is_finished():
            # Taylor expansion up to requested order matches
            return 'taylor-complete'
        # default: no reward
        return None
    
    def get_state(self): # overrides Environment.get_state
        return self.integral_state
    
    def _get_state_index(self, term_index, term_offset, symbol_col): #overrides MathStackEnvironment._get_state_index
        return (term_index * self.size + term_offset) * len(self.symbols) + symbol_col
    
    def get_state_tensor(self): # overrides Environment.get_state_tensor
        # create empry tensor
        state = torch.zeros(self.get_state_dimensions())
        
        targetStr, targetCode = self.integral_state.get_target_com().strcom()
        if len(targetStr) > self.size:
            self.bad_state = True
            raise IndexError(f"The length ({len(targetStr)}) of the string representation of the target derivative '{targetStr}' exceeds the environment's maximal term size ({self.size}).")
        self._encode_strcom(state, 0, targetStr, targetCode)
        
        guessStr, guessCode = self.integral_state.get_guess_com().strcom()
        if len(guessStr) > self.size:
            self.bad_state = True
            raise IndexError(f"The length ({len(guessStr)}) of the string representation of the current integral guess '{guessStr}' exceeds the environment's maximal term size ({self.size}).")
        self._encode_strcom(state, 1, guessStr, guessCode)
        
        # encode stack (1-hot, except numbers if digits not resolved)
        for stackIndex, stackEntry in enumerate(reversed(self.stack)):
            entryStr, entryCode = stackEntry.strcom()
            if len(entryStr) > self.size:
                self.bad_state = True
                raise IndexError(f"The length ({len(entryStr)} of the string representation of stack entry {stackIndex + 1} exceeds the environment's maximal term size ({self.size}).")
            self._encode_strcom(state, 2 + stackIndex, entryStr, entryCode)
        
        # encode Taylor coefficient differences
        scaledTaylorDiff = self.get_taylor_differences() / self.number_scale
        #print(f"taylor diff: {taylorDiff}")
        #taylorDiff /= self.number_scale
        if scaledTaylorDiff.abs().max() > self.number_absmax:
            self.bad_state = True
            raise OverflowError("The rescaled Taylor differences '{taylorDiff}' exceed the environment's absolute-value cap {self.number_absmax} for rescaled coefficients.")
        state[-self.taylor_order - 2 : -1] = scaledTaylorDiff
        
        return state
    
    def get_symbols(self):
        return self.symbols
    
    def get_task(self): # overrides Environment.get_task
        return self.integral_state.get_target()
    
    def depr_get_taylor_differences(self):
        taylorDiff = torch.zeros((self.taylor_order + 1,), dtype = self.dtype)
        
        targetDeriv = self.integral_state.get_target()
        guessDeriv = sympy.simplify(self.integral_state.get_guess().diff(self.variable))
        for n in range(self.taylor_order+1):
            diff = targetDeriv.subs(self.variable, self.taylor_point) - guessDeriv.subs(self.variable, self.taylor_point)
            try:
                taylorDiff[n] = float(diff)
            except:
                self.bad_state = True
                raise OverflowError(f"Divergence of the Taylor coefficient difference between {targetDeriv} and {guessDeriv} at order {n}.")
            
            try:
                targetDeriv = sympy.simplify(targetDeriv.diff(self.variable) / (n+1))
                guessDeriv = sympy.simplify(guessDeriv.diff(self.variable) / (n+1))
            except Exception as err:
                self.bad_state = True
                raise RuntimeError(f"Error upon calculating the {n}-th derivative of the target and/or guess expressions: {err}")
        return taylorDiff
    
    def get_taylor_differences(self):
        try:
            return self.integral_state.get_taylor_differences(
                self.variable,
                x0 = self.taylor_point,
                order = self.taylor_order,
                dtype = self.dtype
            )
        except Exception as err:
            self.bad_state = True
            raise RuntimeError(f"Error upon calculating the series expansion of the target-guess difference: {err}")
    
    def get_variable(self):
        return self.variable
    
    def is_bad(self): # overrides Environment.is_bad
        return self.bad_state
    
    def is_finished(self): # overrides Environment.is_finished
        # NOTE:
        #    "finished" means that the equation cannot be simplified further, either because it is in the form "x=<number>" or because it is ill-conditioned
        try:
            return torch.abs(self.get_taylor_differences()).max() <= self.taylor_threshold
        except (OverflowError, RuntimeError):
            return False
    
    def is_solved_symbolically(self):
        return (sympy.simplify(self.integral_state.get_target() - self.integral_state.get_guess().diff(self.variable)) == 0)
    
    def set_task(self, target_derivative):
        self.integral_state = isympy.integrals.IntegralGuess(
                target_derivative = target_derivative,
                guess = sympy.core.numbers.Integer(0)
            )
        if self.number_strlenmax < math.inf:
            self.integral_state.get_target_com().limit_number_strlen(self.number_strlenmax)
            self.integral_state.get_guess_com().limit_number_strlen(self.number_strlenmax)
        if self.number_denominator_absmax < math.inf:
            self.integral_state.get_target_com().limit_rational_denominator(self.number_denominator_absmax)
            self.integral_state.get_guess_com().limit_rational_denominator(self.number_denominator_absmax)
        
        self._stack_clear()
        self.bad_state = False
        self.step_count = 0
#END CLASS IntegrationEnvironment
        

class WalkerEnvironment(Environment):
    def __init__(self,
                 size,
                 target,
                 actions,
                 rewards,
                 check_operation_validity = True,
                 dtype = torch.float32):
        Environment.__init__(self,
                             size = size,
                             actions = actions,
                             rewards = rewards,
                             check_operation_validity = check_operation_validity,
                             dtype = dtype)
        self.set_task(target)
        self.actions = actions
        self.rewards = rewards
        
        if 'excess-step-penalty' not in self.rewards:
            self.rewards['excess-step-penalty'] = 0
        
        self.position = self.size // 2 # default initial position
        
        
    def __str__(self):
        sEnv = '[ENV] '
        sPos = '[POS] '
        for k in range(self.size):
            if k == self.target:
                sEnv += 'X'
            else:
                sEnv += '.'
            
            if k == self.position:
                sPos += '^'
            else:
                sPos += ' '
        return sEnv + '\n' + sPos
    
    def get_reward(self, status):
        if status == 'complete':
            return self.rewards['complete'] - self.rewards['excess-step-penalty'] * (self.step_count - abs(self.target -self.size // 2))
        elif status in self.rewards:
            return self.rewards[status]
        else:
            return 0
    
    def get_state(self): # overrides Environment.get_state
        return self.position
    
    def get_state_dimensions(self): # overrides Environment.get_state_dimensions
        return (self.size, 2)
    
    def get_state_tensor(self):
        # create empty tensor
        state = torch.zeros(self.get_state_dimensions())
        
        # encode target
        state[self.target, 0] = 1
        # encode position
        state[self.position, 1] = 1
        
        return state
    
    def get_task(self): # overrides Environemnt.get_task
        return self.target
    
    def is_finished(self):
        return (self.target == self.position)
    
    def can_move_cursor(self, steps):
        newPos = self.position + steps
        return (0 <= newPos and newPos < self.size)
    
    def move_cursor(self, steps):
        self.position += steps
        return SUCCESS
            
        
    def set_task(self, target): # overrides Environment.set_task
        self.target = target
        self.position = self.size // 2
        self.step_count = 0
        
    def step(self, action_index): # overrides Environment.step
        self.step_count += 1
        
        if 0 <= action_index and action_index < len(self.actions):
            status = self.actions[action_index].do(self)
            if status == SUCCESS:
                if self.is_finished():
                    return 'complete'
                elif self.position < 0:
                    self.position = 0
                    return 'out-of-bounds'
                elif self.position >= self.size:
                    self.position = self.size - 1
                    return 'out-of-bounds'
                elif status == ERROR:
                    raise(RuntimeError("An unspecified error occurred when performing the selected action."))
            elif status < 0:
                return 'invalid-action'
            # default: no reward
            return None
        else:
            raise IndexError(f"Invalid action selection ({action_index}): must be an integer between 0 and {len(self.actions) - 1} (incl.)")
# END class WalkerEnvironment

class CopyistEnvironment(Environment):
    def __init__(self,
                 size,
                 source,
                 actions,
                 rewards,
                 symbols,
                 dtype = torch.float32):
        Environment.__init__(self,
                             size = size,
                             actions = actions,
                             rewards = rewards,
                             dtype = dtype)
        self.set_task(source)
        
        self.symbols = symbols
        self.symbols_dict = {}
        for k, s in enumerate(self.symbols):
            self.symbols_dict[s] = k
        
        
    def __str__(self):
        srcStr = f'[SRC] {self.source}'
        cpyStr = f'[CPY] {self.copy}'
        return srcStr + '\n' + cpyStr
        
    def __encode_str(self, tensor, string, dim):
        for k, ch in enumerate(string):
            tensor[dim, k, self.symbols_dict[ch]] = 1
    
    def clear_tape(self):
        self.copy = ""
        return SUCCESS
    
    def get_task(self): # overrides Environment.get_task
        return self.source
    
    def get_state(self): # overrides Environment.get_state
        return self.copy
    
    def get_state_dimensions(self): # overrides Environment.get_state_dimensions
        return (2, self.size, len(self.symbols))
    
    def get_state_tensor(self): # overrides Environment.get_state_tensor
        # create empty tensor
        state = torch.zeros(self.get_state_dimensions())
        
        # source
        self.__encode_str(state, self.source, 0)
        # copy
        self.__encode_str(state, self.copy, 1)
        
        return state
    
    def get_symbols(self):
        return self.symbols
    
    def is_finished(self): # overrides Environment.is_finished
        return (self.source == self.copy)
    
    def can_push_to_tape(self, symbol):
        return (len(self.copy) + len(symbol) <= self.size \
                    and symbol in self.symbols)
    
    def push_to_tape(self, symbol):
        if symbol in self.symbols:
            self.copy = symbol + self.copy
            if len(self.copy) > self.size:
                self.copy = self.copy[0:self.size]
                return STACK_OVERFLOW
            else:
                return SUCCESS
        else:
            return INVALID_OPERATION
    
    def set_task(self, source): # overrides Environment.set_task
        self.source = source
        self.copy = ""
        self.step_count = 0
# END class CopyistEnvironment
