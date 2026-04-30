#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 24 16:20:12 2021

@author: dabelow
"""

import copy
import sympy

import isympy

class Action():
    def __init__(self):
        pass
    
    def can_do(self, env):
        return True
    
    def do(self, env):
        return isympy.transform.SUCCESS
    
    def short_str(self):
        return str(self)

class Abort(Action):
    def __init__(self):
        pass
    
    def __eq__(self, other):
        return isinstance(other, Abort)
    
    def __str__(self):
        return "[abort]"
    
    def do(self, env):
        return env.report_invalid_equation()

class ApplyOnEquation(Action):
    def __init__(self, operator_info, from_right = True):
        Action.__init__(self)
        if isinstance(operator_info, isympy.comterm.OperatorInfo):
            self.operator_info = operator_info
        elif isinstance(operator_info, sympy.Expr):
            self.operator_info = isympy.comterm.OPERATOR_LOOKUP[operator_info]
        elif isinstance(operator_info, str):
            self.operator_info = isympy.comterm.OPERATOR_LOOKUP_BY_SYMBOL[operator_info]
        else:
            raise TypeError(f"Cannot convert '{operator_info}' to isympy.comterm.OperatorInfo.")
            
        self.from_right = from_right
        
    def __eq__(self, other):
        return isinstance(other, ApplyOnEquation) and self.operator_info == other.operator_info and self.from_right == other.from_right
    
    def __str__(self):
        return f"[apply on equation: {self.operator_info.symbol} from {'right' if self.from_right else 'left'}]"
    
    def short_str(self): # overrides Action.short_str
        sstr = f"(eqn) {self.operator_info.symbol}"
        if not self.operator_info.is_commutative:
            if self.from_right:
                sstr += " [R]"
            else:
                sstr += " [L]"
        return sstr
    
    def can_do(self, env): # overrides Action.can_do
        return env.can_apply_on_equation(self.operator_info, self.from_right)
    
    def do(self, env):
        return env.apply_on_equation(self.operator_info, self.from_right)

class ApplyOnGuess(Action):
    def __init__(self, operator_info, from_right = True):
        Action.__init__(self)
        if isinstance(operator_info, isympy.comterm.OperatorInfo):
            self.operator_info = operator_info
        elif isinstance(operator_info, sympy.Expr):
            self.operator_info = isympy.comterm.OPERATOR_LOOKUP[operator_info]
        elif isinstance(operator_info, str):
            self.operator_info = isympy.comterm.OPERATOR_LOOKUP_BY_SYMBOL[operator_info]
        else:
            raise TypeError(f"Cannot convert '{operator_info}' to isympy.comterm.OperatorInfo.")
            
        self.from_right = from_right
        
    def __eq__(self, other):
        return isinstance(other, ApplyOnGuess) and self.operator_info == other.operator_info and self.from_right == other.from_right
    
    def __str__(self):
        return f"[apply on guess: {self.operator_info.symbol} from {'right' if self.from_right else 'left'}]"
    
    def can_do(self, env): # overrides Action.can_do
        return env.can_apply_on_guess(self.operator_info, self.from_right)
    
    def do(self, env): # overrides Action.do
        return env.apply_on_guess(self.operator_info, self.from_right)

class ApplyOnStack(Action):
    def __init__(self, operator_info):
        Action.__init__(self)
        if isinstance(operator_info, isympy.comterm.OperatorInfo):
            self.operator_info = operator_info
        elif isinstance(operator_info, sympy.Expr):
            self.operator_info = isympy.comterm.OPERATOR_LOOKUP[operator_info]
        elif isinstance(operator_info, str):
            self.operator_info = isympy.comterm.OPERATOR_LOOKUP_BY_SYMBOL[operator_info]
        else:
            raise TypeError(f"Cannot convert '{operator_info}' to isympy.comterm.OperatorInfo.")

    def __eq__(self, other):
        return isinstance(other, ApplyOnStack) and self.operator_info == other.operator_info

    def __str__(self):
        return f"[apply on stack: {self.operator_info.symbol}]"
    
    def short_str(self): # overrides Action.short_str
        return f"(stack) {self.operator_info.symbol}"
    
    def can_do(self, env): # overrides Action.can_do
        return env.can_apply_on_stack(self.operator_info)
    
    def do(self, env): # overrides Action.do
        return env.apply_on_stack(self.operator_info)

class Move(Action):
    def __init__(self,
                 steps):
        Action.__init__(self)
        self.steps = steps
        
    def __eq__(self, other):
        return isinstance(other, Move) and self.steps == other.steps
        
    def __str__(self):
        return f"[move: {self.steps}]"
        
    def can_do(self, env): # overrides Action.can_do
        return env.can_move_cursor(self.steps)
    
    def do(self, env): # overrides Action.do
        return env.move_cursor(self.steps)
    
class PushTerm(Action):
    def __init__(self,
                 target = None,
                 numbers_only = False):
        Action.__init__(self)
        self.target = target
        self.numbers_only = numbers_only
        
    def __eq__(self, other):
        return isinstance(other, PushTerm) and self.target == other.target
        
    def __str__(self):
        return f"[push term to stack: {'default' if self.target is None else self.target}]"
    
    def short_str(self):
        return f"(stack) push eqn. {'default' if self.target is None else self.target}"
        
    def can_do(self, env): # overrides Action.can_do
        target = self.target
        if target is None:
            target = env.get_position()
        if self.numbers_only:
            eqn = env.get_state()
            return eqn.is_valid_offset(target) and eqn.get_term(target).is_number
        else:
            return env.get_state().is_valid_offset(target)
    
    def do(self, env): # overrides Action.do
        try:
            target = self.target
            if target is None:
                target = env.get_position()
            term = copy.copy(env.get_state().get_term(target))
            return env.push_to_stack(term)
        except IndexError:
            return isympy.transform.INVALID_TARGET

class OldPushTerm(Action):
    def __init__(self,
                 target,
                 numbers_only = False):
        PushTerm.__init__(self, target, numbers_only)
    
    def __eq__(self, other):
        return isinstance(other, PushTerm) and self.target == other.target
        
    def __str__(self):
        return f"[(old) push term to stack: {'default' if self.target is None else self.target}]"
    
    def short_str(self):
        return f"(stack) push eqn. {'default' if self.target is None else self.target} (old)"
        
    def can_do(self, env): # overrides Action.can_do
        target = self.target
        if target is None:
            target = env.get_position()
        elif target < 0:
            #print("CHECK: FLIP TARGET:")
            #print(f"old={target}")
            target = -target - len(env.get_state().get_LHS_com()) - 1
            #print(f"new={target}")
            if target >= 0:
                return False # no longer on left-hand side after flip
        if self.numbers_only:
            return env.get_state().is_valid_offset(target) and env.get_state().get_term(target).is_number
        else:
            return env.get_state().is_valid_offset(target)
        
    def do(self, env): # overrides Action.do
        try:
            target = self.target
            if target is None:
                target = env.get_position()
            elif target < 0:
                #print("DO: FLIP TARGET:")
                #print(f"old={target}")
                target = -target - len(env.get_state().get_LHS_com()) - 1
                if target >= 0:
                    return isympy.transform.INVALID_TARGET
                #print(f"new={target}")
                
            term = copy.copy(env.get_state().get_term(target))
            return env.push_to_stack(term)
        except IndexError:
            return isympy.transform.INVALID_TARGET
        
class PushConstant(Action):
    def __init__(self,
                 term):
        Action.__init__(self)
        if not isinstance(term, sympy.Expr):
            term = sympy.sympify(term)
        self.term = term
        
    def __eq__(self, other):
        return isinstance(other, PushConstant) and self.term == other.term
        
    def __str__(self):
        return f"[push constant to stack: {self.term}]"
    
    def short_str(self):
        return f"(stack) push {self.term}"
    
    def can_do(self, env): # overrides Action.can_do
        #print(f"check validity: {self.term}")
        #print(env)
        #print(f"result: {(self.term != 0 or env.stack_mode_append)}")
        return (self.term != 0 or env.stack_mode_append)
    
    def do(self, env): # overrides Action.do
        return env.push_to_stack(self.term, appendToTop = True)
    
class PushRandomTerm(Action):
    def __init__(self,
                 term_generator):
        Action.__init__(self)
        self.term_generator = term_generator
        
    def __eq__(self, other):
        return isinstance(other, PushRandomTerm) and self.term_generator == other.term_generator
    
    def __str__(self):
        return f"[push random term to stack, generator: {self.term_generator}]"
    
    def short_str(self):
        return f"(stack) push random ({self.term_generator})"
    
    def can_do(self, env): # overrides Action.can_do
        return True
    
    def do(self, env): # overrides Action.do
        return env.push_to_stack(self.term_generator.generate_sample())
        
class RewriteEquation(Action):
    def __init__(self,
                 name,
                 ftransform,
                 target = None):
        Action.__init__(self)
        self.name = name
        self.ftransform = ftransform
        self.target = target
        
    def __eq__(self, other):
        return isinstance(other, RewriteEquation) and self.name == other.name
    
    def __str__(self):
        return f"[rewrite equation: {self.name}]"
    
    def can_do(self, env): # overrides Action.can_do
        return env.can_rewrite_equation(self.target)
    
    def do(self, env):
        return env.rewrite_equation(self.ftransform, target = self.target)
    
class Submit(Action):
    def __init__(self):
        Action.__init__(self)
    
    def can_do(self, env): # overrides Action.can_do
        return env.can_submit()
    
    def do(self, env): # overrides Action.do
        return env.submit()
    
    def short_str(self): # overrides Action.short_str
        return '[submit]'
    
class Transform(Action):
    def __init__(self,
                 name,
                 ftransform,
                 target = None):
        Action.__init__(self)
        self.name = name
        self.ftransform = ftransform
        self.target = target
        
    def __str__(self):
        return f"[transform: {self.name} on {'default' if self.target is None else self.target}]"
        
    def do(self, env): # overrides Action.do
        return env.transform_equation(self.ftransform, self.target)

class ClearTape(Action):
    def __init__(self):
        Action.__init__(self)
        
    def __eq__(self, other):
        return isinstance(other, ClearTape)
    
    def __str__(self):
        return "[clear tape]"
    
    def do(self, env): # overrides Action.do
        return env.clear_tape()

class PushSymbol(Action):
    def __init__(self,
                 symbol):
        Action.__init__(self)
        self.symbol = symbol
        
    def __eq__(self, other):
        return (isinstance(other, PushSymbol) and self.symbol == other.symbol)
    
    def __str__(self):
        return f"[push symbol to tape: {self.symbol}]"
    
    def can_do(self, env): # overrides Action.can_do
        return env.can_push_to_tape(self.symbol)
    
    def do(self, env): # overrides Action.do
        return env.push_to_tape(self.symbol)

ACTION_SET_STANDARD_WITH_TAPE_SHIFTS = [
        # moves
        Move(-1), # move left
        Move(1), # move right
        # rearrangements
        Transform('evaluate', isympy.transform.evaluate),
        Transform('expand', isympy.transform.expand),
        Transform('factor', isympy.transform.factor),
        # equivalence transformations
        Transform('eq_subtract', isympy.transform.subtract),
        Transform('eq_divide', isympy.transform.divide)
    ]

ACTION_SET_STANDARD_POLISH = [
        # rearrangements
        Transform('evaluate', isympy.transform.evaluate),
        Transform('expand', isympy.transform.expand),
        Transform('factor', isympy.transform.factor),
        # equivalence transformations
        Transform('eq_subtract', isympy.transform.subtract),
        Transform('eq_divide', isympy.transform.divide)
    ]

def get_com_stack_action_set(num_base = 2, operator_list = isympy.comterm.OPERATOR_LIST, is_complex_coeff = False, include_random_push = False):
    actionSetStackCom = []
    # stack push: digits
    for k in range(-1, num_base):
        actionSetStackCom.append(PushConstant(sympy.core.numbers.Integer(k)))
        
    # stack push: imaginary unit
    if is_complex_coeff:
        actionSetStackCom.append(PushConstant(sympy.I))
        
    # stack push: random rational
    if include_random_push:
        intPattern = isympy.randterm.IntegerPattern(-50, 50)
        posIntPattern = isympy.randterm.IntegerPattern(1, 10)
        fracPattern = isympy.randterm.RationalPattern(intPattern, posIntPattern)
        if is_complex_coeff:
            actionSetStackCom.append(PushRandomTerm(term_generator = isympy.randterm.TermGenerator('a+I*b', ['a', 'b'], [fracPattern, fracPattern])))
        else:
            actionSetStackCom.append(PushRandomTerm(term_generator = isympy.randterm.TermGenerator('a', ['a'], [fracPattern])))
        
    # stack apply: basic operators
    for opInfo in operator_list:
        actionSetStackCom.append(ApplyOnStack(opInfo))
        
    return actionSetStackCom

def get_com_eqn_action_set():
    actionSetEqnCom = []    
    # equation apply: basic operators
    for opInfo in isympy.comterm.OPERATOR_LIST:
        actionSetEqnCom.append(ApplyOnEquation(opInfo))
        if opInfo.alignment == 0 and not opInfo.is_commutative:
            actionSetEqnCom.append(ApplyOnEquation(opInfo, from_right = False))
    return actionSetEqnCom
        
ACTION_SET_STANDARD_COM = get_com_stack_action_set() + get_com_eqn_action_set()
        