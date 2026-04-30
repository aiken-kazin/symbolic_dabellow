#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 24 12:23:46 2021

@author: dabelow
"""

import math
import sympy

from isympy.polish import sympy_to_polish, polish_to_sympy, polish_to_str
from isympy.comterm import ComTerm

class Equation():
    def __init__(self,
                 lhs,
                 rhs):
        self.lhs = lhs
        self.rhs = rhs
    
    def __len__(self):
        return len(str(self))
    
    def __str__(self):
        #return self.strcode_LHS()[0] + " = " + self.strcode_RHS()[0]
        return f"{self.get_LHS()} = {self.get_RHS()}"
    
    def get_LHS(self):
        return self.lhs
    
    def get_term(self, offset):
        # NOTE: This function should be overridden by
        #     commented subclasses to return more refined
        #     subterms of either side of the equation
        if offset < 0:
            return self.lhs
        else:
            return self.rhs
    
    def get_RHS(self):
        return self.rhs
    
    def get_polynomial_degree(self, variable):
        if isinstance(variable, str):
            variable = sympy.core.symbol.Symbol(variable)
        return max(sympy.degree(self.lhs, variable), sympy.degree(self.rhs, variable))
    
    def get_variables(self):
        lhsVars = self.lhs.free_symbols
        rhsVars = self.rhs.free_symbols
        return list(set(list(lhsVars) + list(rhsVars)))
    
    def is_ill_conditioned(self, variable):
        if isinstance(variable, str):
            variable = sympy.core.symbol.Symbol(variable)
        return (variable not in self.lhs.free_symbols and variable not in self.rhs.free_symbols)
    
    def is_solved(self, variable, assumptions = []):
        solved, _, _ = self.is_solved_with_assumptions(variable, assumptions)
        return solved
    
    def is_solved_with_assumptions(self, variable, assumptions = []):
        if isinstance(variable, str):
            variable = sympy.core.symbol.Symbol(variable)
        
        #print(f"check for solution:")
        #print(f"lhs={self.lhs}, free={self.lhs.free_symbols}")
        #print(f"rhs={self.rhs}, free={self.rhs.free_symbols}")
        
        value = None
        if self.lhs == variable and variable not in self.rhs.free_symbols:
            value = self.rhs
        elif self.rhs == variable and variable not in self.lhs.free_symbols:
            value = self.lhs
        
        if value is None:
            return False, None, None
        
        # check if assumptions hold for solution
        indeterminateAssumptions = []
        violatedAssumptions = []
        for assumption in assumptions:
            try:
                if not assumption.is_satisfied(variable, value):
                    print(f"Candidate solution {variable}={value} violates assumption {assumption}.")
                    violatedAssumptions.append(assumption)
            except:
                print(f"Cannot verify assumption {assumption} for candidate solution {variable}={value}.")
                # NOTE: This can mean that the assumption
                #    still depends on other constants
                #    and is hence indeterminate
                indeterminateAssumptions.append(assumption)
                #return False
        if len(violatedAssumptions) <= 0:
            # all assumptions verified (or indeterminate)
            return True, value, indeterminateAssumptions
        else:
            return False, value, violatedAssumptions
                
    def is_valid_offset(self, offset):
        return True
    
    def set_LHS(self, lhs):
        self.lhs = lhs
    
    def set_RHS(self, rhs):
        self.rhs = rhs
    
    def strcode_LHS(self):
        s = str(self.lhs)
        return s, s
    
    def strcode_RHS(self):
        s = str(self.rhs)
        return s, s
       

class PolishEquation(Equation):
    def __init__(self,
                 lhs,
                 rhs):
        Equation.__init__(self, lhs, rhs)
        self.cLHS = sympy_to_polish(lhs)
        self.cRHS = sympy_to_polish(rhs)
    
    def __len__(self):
        return len(self.cLHS) + len(self.cRHS) + 1
    
    def get_LHS_polish(self):
        return self.cLHS
    
    def get_term_with_shifts(self, offset):
        if offset < 0:
            raise(IndexError("Invalid offset specification in equation: negative index."))
        elif offset < len(self.cLHS):
            c, endOffset = polish_to_sympy(self.cLHS, offset)
            return c
        elif offset == len(self.cLHS):
            raise(IndexError("Invalid offset specification in equation: spacing index between LHS and RHS is not a term."))
        elif offset < len(self.cLHS) + 1 + len(self.cRHS):
            c, endOffset = polish_to_sympy(self.cRHS, offset - len(self.cLHS) - 1)
            return c
        else:
            raise(IndexError("Invalid offset specification in equation: exceeds number of terms."))
            
    def get_term(self, offset): # overrides Equation.get_term
        """
        Return the term at the specified offset in the
        equations polish string.
        Negative indices refer to the left-hand side,
        nonnegative indices to the right-hand side

        Parameters
        ----------
        offset : int
            offset of the selected term

        Returns
        -------
        c : SymPy object
            the term at the specified offset

        """
        
        if offset < 0:           
            c, endOffset = polish_to_sympy(self.cLHS, -offset - 1)
            return c
        else:
            c, endOffset = polish_to_sympy(self.cRHS, offset)
            return c
            
    def get_RHS_polish(self):
        return self.cRHS
    
    def set_LHS(self, lhs):
        Equation.set_LHS(self, lhs)
        self.cLHS = sympy_to_polish(lhs)
    
    def set_RHS(self, rhs):
        Equation.set_RHS(self, rhs)
        self.cRHS = sympy_to_polish(rhs)
    
    def str_polish(self):
        return self.str_LHS() + '|' + self.str_RHS()
    
    def strcode_LHS(self): # overrides Equation.str_LHS
        return polish_to_str(self.cLHS)[::-1], list(reversed(self.cLHS))
    
    def strcode_RHS(self): # overrides Equation.str_RHS
        return polish_to_str(self.cRHS), self.cRHS
    
    
class ComEquation(Equation):
    def __init__(self,
                 lhs,
                 rhs):
        Equation.__init__(self, lhs, rhs)
        self.set_LHS(lhs)
        self.set_RHS(rhs)
    
    def from_string(str):
        lhs, rhs = str.split('=')
        return ComEquation(sympy.sympify(lhs), sympy.sympify(rhs))
    
    def get_highest_operator_priority(self):
        opInfo = self.get_highest_priority_operator_info()
        if opInfo is None:
            return math.inf
        else:
            return opInfo.priority
    
    def get_highest_priority_operator_info(self):
        lhsTopInfo = self.comLHS.get_highest_priority_operator_info()
        rhsTopInfo = self.comRHS.get_highest_priority_operator_info()
        if lhsTopInfo is None:
            return rhsTopInfo
        elif rhsTopInfo is None:
            return lhsTopInfo
        elif lhsTopInfo.priority < rhsTopInfo.priority:
            return lhsTopInfo
        else:
            return rhsTopInfo
        
    def get_LHS_com(self):
        return self.comLHS
    
    def get_term(self, offset): # overrides Equation.get_term
        if offset < 0:
            # CAUTION: deprecated convention used right-hand alignment
            #     for left-hand side of equation
            #return self.comLHS.get_term(len(self.comLHS) + offset)
            return self.comLHS.get_term(-offset - 1)
        else:
            return self.comRHS.get_term(offset)
    
    def get_RHS_com(self):
        return self.comRHS
    
    def is_valid_offset(self, offset): # overrides Equation.is_valid_offset
        if offset < 0:
            return (-offset <= len(self.comLHS))
        else:
            return (offset < len(self.comRHS))
    
    def set_LHS(self, lhs):
        self.comLHS = ComTerm.from_sympy(lhs)
        Equation.set_LHS(self, self.comLHS.to_sympy())
        
    def set_RHS(self, rhs):
        self.comRHS = ComTerm.from_sympy(rhs)
        Equation.set_RHS(self, self.comRHS.to_sympy())
        
    def shuffle(self):
        self.comLHS.shuffle()
        #Equation.set_LHS(self, self.comLHS.to_sympy())
        self.comRHS.shuffle()
        #Equation.set_RHS(self, self.comRHS.to_sympy())
        
    def strcode_LHS(self): # overrides Equation.str_LHS
        return self.comLHS.strcom()
    
    def strcode_RHS(self): # overrides Equation.str_RHS
        return self.comRHS.strcom()
    
   