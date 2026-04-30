#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic transformations on equations,
which are made available as actions to the learner.

Created on Fri Dec 24 13:41:12 2021

@author: Lennart Dabelow
"""

import sympy

import isympy
from isympy.eqns import Equation
from isympy.polish import sympy_to_polish, polish_to_sympy
from isympy.comterm import ComTerm

SUCCESS = 0
ERROR = -1
INVALID_TARGET = -2
INVALID_OPERATION = -3
UNSUPPORTED_OPERATION = -4
STACK_OVERFLOW = -8
STACK_UNDERFLOW = -16
OUT_OF_SCOPE = -32
EXCESSIVE_RESOURCES = -64

def _equiv_transform(eqn, offset, func):
    """
    Apply the same operation (func) involving the term at the
    specified offset to both sides of the equation.

    Parameters
    ----------
    eqn : Equation
        the equation to be transformed
    offset : int
        offset in the equation's total Polish chain,
        which is cLHS + ['|'] + cRHS
    func : function Term x Term -> Term
        operation to apply on both sides;
        the first argument is the respective side of the
        equation, the second argument is the selected term

    Returns
    -------
    int, Equation
        a status code and the transformed equation

    """
    try: 
        term = eqn.get_term(offset)
        return SUCCESS, Equation(func(eqn.get_LHS(), term), func(eqn.get_RHS(), term))
    except IndexError:
        return INVALID_TARGET, eqn

def divide(eqn, offset):
    """
    Divide both sides of the equation by the term at the
    specified offset.

    Parameters
    ----------
    eqn : Equation
        the equation to be transformed
    offset : int
        offset in the equation's total Polish chain,
        which is cLHS + ['|'] + cRHS

    Returns
    -------
    int, Equation
        a status code and the transformed equation

    """
    return _equiv_transform(eqn,
                            offset,
                            lambda expr, term: expr / term)
    
def subtract(eqn, offset):
    """
    Subtract the term at the specified offset from both sides
    of the equation

    Parameters
    ----------
    eqn : Equation
        the equation to be transformed
    offset : int
        offset in the equation's total Polish chain,
        which is cLHS + ['|'] + cRHS

    Returns
    -------
    int, Equation
        a status code and the transformed equation

    """
    return _equiv_transform(eqn,
                            offset,
                            lambda expr, term: expr - term)
        
    
def _rearrange_term_with_shifts(eqn, offset, func):
    """
    Apply the provided function to the term at the specified
    offset in the equation.

    Parameters
    ----------
    eqn : Equation
        the equation to be transformed
    offset : int
        offset in the equation's total Polish chain,
        which is cLHS + ['|'] + cRHS
    func : function Term -> Term
        transformation to apply to the selected term

    Returns
    -------
    int, Equation
        a status code and the transformed equation

    """
    try:
        cLHS = eqn.get_LHS_polish()
        cRHS = eqn.get_RHS_polish()
        if offset < 0 or offset > len(cLHS) + len(cRHS) + 1:
            return INVALID_TARGET, eqn
        elif offset == len(cLHS):
            # apply to both sides of the equation
            return SUCCESS, Equation(func(eqn.get_LHS()), func(eqn.get_RHS()))
        else:
            if offset < len(cLHS):
                term, endOffset = polish_to_sympy(cLHS, offset)
                cLHS = cLHS[:offset] + sympy_to_polish(func(term)) + cLHS[endOffset:]
            else:
                offset = offset - len(cLHS) - 1
                term, endOffset = polish_to_sympy(cRHS, offset)
                cRHS = cRHS[:offset] + sympy_to_polish(func(term)) + cRHS[endOffset:]
            lhs, _ = polish_to_sympy(cLHS)
            rhs, _ = polish_to_sympy(cRHS)
            return SUCCESS, Equation(lhs, rhs)
    except IndexError:
        return ERROR, eqn
    
def _rearrange_term(eqn, offset, func):
    """
    Apply the provided function to the term at the specified
    offset in the equation.
    
    Parameters
    ----------
    eqn : Equation
        the equation to be transformed
    offset : int
        offset in the equation's Polish chain or com-representation;
        negative indices refer to left-hand side,
        positive indices to right-hand side
    func : function Term -> Term
        transformation to apply to the selected term
    
    Returns
    -------
    int, Equation
        a status code and the transformed equation
    
    """
    try:
        if isinstance(eqn, isympy.eqns.PolishEquation):
            #TODO: add option of apply transformation to
            #    both sides of the equation?
            # apply to both sides of the equation
            #return SUCCESS, Equation(func(eqn.get_LHS()), func(eqn.get_RHS()))
            cLHS = eqn.get_LHS_polish()
            cRHS = eqn.get_RHS_polish()
            if offset < 0: # left-hand side
                offset = -offset - 1
                term, endOffset = polish_to_sympy(cLHS, offset)
                cLHS = cLHS[:offset] + sympy_to_polish(func(term)) + cLHS[endOffset:]
            else: # right-hand side
                term, endOffset = polish_to_sympy(cRHS, offset)
                cRHS = cRHS[:offset] + sympy_to_polish(func(term)) + cRHS[endOffset:]
            lhs, _ = polish_to_sympy(cLHS)
            rhs, _ = polish_to_sympy(cRHS)
            return SUCCESS, isympy.eqns.PolishEquation(lhs, rhs)
        elif isinstance(eqn, isympy.eqns.ComEquation):
            # obtain sub term from equation
            term = eqn.get_term(offset)
            #print(f"target term: '{term}'")
            # rearrange term
            newTermSympy = func(term.to_sympy(evaluate = True))
            # replace in original equation tree
            if term.parent is None:
                # top-level expression
                if offset < 0:
                    # left-hand side
                    eqn.set_LHS(newTermSympy)
                else:
                    # right-hand side
                    eqn.set_RHS(newTermSympy)
            else:
                newTerm = ComTerm.from_sympy(newTermSympy)
                newTerm.parent = term.parent
                newTerm.parent_index = term.parent_index
                term.parent.arguments[term.parent_index] = newTerm
            return SUCCESS, eqn
        else:
            return INVALID_TARGET, eqn
    except IndexError:
        return ERROR, eqn

def factor(eqn, offset):
    return _rearrange_term(eqn, offset, lambda term : sympy.factor(term))

def evaluate(eqn, offset):
    """
    Evaluate a term within the equation. Essentially calls
    sympy's 'doit()' method on the term and substitutes it
    back into the equation

    Parameters
    ----------
    eqn : Equation
        the equation to be transformed
    offset : int
        offset in the equation's total Polish chain,
        which is cLHS + ['|'] + cRHS

    Returns
    -------
    int, Equation
        a status code and the transformed equation

    """
    return _rearrange_term(eqn, offset, lambda term : term.doit())

def expand(eqn, offset):
    return _rearrange_term(eqn, offset, lambda term : sympy.expand(term))
