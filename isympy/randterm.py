#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 10 12:37:08 2022

@author: dabelow
"""

import random
import numpy as np
import sympy

from rlenv.tasks import TaskGenerator
import isympy


class TermPattern(TaskGenerator):
    def __init__(self,
                 sympy_func,
                 min_args = 1,
                 max_args = 1):
        TaskGenerator.__init__(self)
        
        self.sympy_func = sympy_func
        self.min_args = min_args
        self.max_args = max_args
        
    def generate_sample(self, argPatterns, level = 0):
        # TODO: implement
        pass
    
class ValuePattern(TermPattern):
    def __init__(self,
                 values):
        TermPattern.__init__(self, sympy.core.Expr)
        self.values = values

    def generate_sample(self, argPatterns, level = 0): # overrides TermPattern.generate_sample
        return random.choice(self.values)        
        
class IntegerPattern(TermPattern):
    def __init__(self,
                 vmin,
                 vmax = None,
                 exclusions = []):
        TermPattern.__init__(self, sympy.core.numbers.Integer)
        self.vmin = vmin
        if vmax is None:
            self.vmax = vmin + 1
        else:
            self.vmax = vmax
        self.exclusions = exclusions
        
    def generate_sample(self, argPatterns, level = 0): # overrides TermPattern.generate_sample
        r = sympy.core.numbers.Integer(random.randint(self.vmin, self.vmax - 1))
        while r in self.exclusions:
            r = sympy.core.numbers.Integer(random.randint(self.vmin, self.vmax - 1))
        return r
    
class RationalPattern(TermPattern):
    def __init__(self,
                 num_pattern,
                 denom_pattern):
        self.num_pattern = num_pattern
        self.denom_pattern = denom_pattern
        
    def generate_sample(self, argPatterns, level = 0): # overrides TermPattern.generate_sample
        return self.num_pattern.generate_sample(argPatterns, level) / self.denom_pattern.generate_sample(argPatterns, level)
    
class VariablePattern(TermPattern):
    def __init__(self,
                 symbol,
                 postfix = []):
        TermPattern.__init__(self, sympy.core.symbol.Symbol)
        self.symbol = symbol
        self.postfix = postfix
        
    def generate_sample(self, argPatterns, level = 0): # overrides TermPattern.generate_sample
        symbol = self.symbol
        if len(self.postfix) > 0:
            symbol += str(self.postfix[int(random.random() * len(self.postfix))])
        return sympy.core.symbol.Symbol(symbol)
    
class CompositePattern(TermPattern):
    def __init__(self,
                 patterns,
                 shares):
        TermPattern.__init__(self, None)
        
        self.patterns = patterns
        self.cumProbs = np.cumsum(shares)
        if self.cumProbs[-1] != 1.0:
            self.cumProbs /= self.cumProbs[-1]
        
        
    def generate_sample(self, argPatterns, level = 0): # overrides TermPattern.generate_sample
        r = random.random()
        index = 0
        while (index+1 < len(self.cumProbs) and self.cumProbs[index] < r):
            index += 1
        
        return self.patterns[index].generate_sample(argPatterns, level)
        
class TermGenerator(TaskGenerator):
    def __init__(self,
                 term,
                 constants = [],
                 patterns = []):
        TaskGenerator.__init__(self)
        
        if isinstance(term, str):
            self.term = sympy.sympify(term)
        else:
            self.term = term
        
        self.constants = constants
        self.patterns = patterns
        
    def __str__(self):
        return str(self.term)
        
    def generate_sample(self, argPatterns = []): # overrides TaskGenerator.generate_sample
        # Note: argPatterns argument for compatibilty with TermPattern interface
        substitutions = {}
        for c, p in zip(self.constants, self.patterns):
            value = p.generate_sample([])
            substitutions[c] = value
        return self.term.subs(substitutions)
    
class ExcludedValueTermGenerator(TaskGenerator):
    def __init__(self,
                 term_generator,
                 excluded_values = []):
        TaskGenerator.__init__(self)
        
        self.term_generator = term_generator
        self.excluded_values = excluded_values
        
    def __str__(self):
        return f"{self.term_generator} w/o {self.excluded_values}"
    
    def generate_sample(self, argPatterns = []): # overrides TaskGenerator.generate_sample
        candidate = self.term_generator.generate_sample(argPatterns = argPatterns)
        while candidate in self.excluded_values:
            candidate = self.term_generator.generate_sample(argPatterns = argPatterns)
        
        return candidate
    
class LinearTermGenerator(TaskGenerator):
    def __init__(self,
                 patterns):
        TaskGenerator.__init__(self)
        
        self.patterns = patterns
        
    def generate_sample(self):
        random.shuffle(self.patterns)
        mul1 = self.patterns[0].generate_sample(self.patterns)
        mul2 = self.patterns[1].generate_sample(self.patterns)
        add = self.patterns[2].generate_sample(self.patterns)
        return mul1 * mul2 + add
    
class LinkedTermGenerator(TaskGenerator):
    def __init__(self,
                 flink,
                 name = 'linked'):
        TaskGenerator.__init__(self)
        self.flink = flink
        self.name = name
        
    def __str__(self):
        return self.name
    
    def generate_sample(self): # overrides TaskGenerator.generate_sample
        return self.flink()
    
class EquationGenerator(TaskGenerator):
    def __init__(self,
                 eqn_type = isympy.eqns.Equation,
                 variable = 'x',
                 term_generator = TermGenerator(
                         'a+b*x',
                         ['a', 'b'],
                         [IntegerPattern(-10, 10),
                          IntegerPattern(-10, 10)]
                     ),
                 lhs_term_generator = None,
                 rhs_term_generator = None,
                 symmetrize = False,
                 check_conditioning = True):
        TaskGenerator.__init__(self)
        
        self.eqn_type = eqn_type
        self.variable = variable
        if lhs_term_generator is None:
            self.lhs_term_generator = term_generator
        else:
            self.lhs_term_generator = lhs_term_generator
        
        if rhs_term_generator is None:
            self.rhs_term_generator = term_generator
        else:
            self.rhs_term_generator = rhs_term_generator
        
        self.symmetrize = symmetrize
        self.check_conditioning = check_conditioning
        # self.term_generator = TermGenerator([
        #                                      VariablePattern(self.variable),
        #                                      IntegerPattern(-10, 10),
        #                                      IntegerPattern(-10, 10)
        #                                     ]
        #                                    )
        
    def generate_sample(self):
        while True:
            lhs = self.lhs_term_generator.generate_sample()
            rhs = self.rhs_term_generator.generate_sample()
            if self.symmetrize and random.random() < 0.5:
                # randomly swap left- and right-hand sides
                lhs, rhs = rhs, lhs
                
            # collect terms in variable
            lhs = sympy.collect(lhs, self.variable)
            rhs = sympy.collect(rhs, self.variable)
            
            eqn = self.eqn_type(lhs, rhs)
            if not self.check_conditioning or (not eqn.is_solved(self.variable) and not eqn.is_ill_conditioned(self.variable)):
                break
        return eqn