#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 23 16:32:49 2021

@author: dabelow
"""

import copy
import itertools

# import auxiliary class files and names
# into namespace "term"
# in hierarchical order

# root level
from term.Operation import Operation, \
                           OPERATION_TYPE_PREFIX, \
                           OPERATION_TYPE_INFIX, \
                           OPERATION_TYPE_POSTFIX, \
                           EVALUATE_SUCCESS, \
                           EVALUATE_INCOMPLETE, \
                           EVALUATE_ERROR, \
                           EVALUATE_UNKNOWN_OPERATOR

# building on "Operation"
from term.Term import Term

# building on "Term"
from term.Equation import Equation
from term.Number import Number
from term.Symbol import Symbol

from term.Rearrangement import Rearrangement, \
                               REARRANGE_SUCCESS, \
                               REARRANGE_ERROR, \
                               REARRANGE_UNSUPPORTED

OPERATION_EQUATION = Operation('=', 1000, commutative = True)
OPERATION_SUM = Operation('+', 100, associative = True, commutative = True)
OPERATION_PRODUCT = Operation('*', 50, associative = True, commutative = True)
#OPERATION_DIVISION = Operation('/', 49)
OPERATION_POWER = Operation('^', 20)
OPERATION_NONE = Operation(None, 0)

def evaluate_numerics(operation, operands,
                      allow_inexact = False):
    """
    Perform an operation on a set of numeric operands

    Parameters
    ----------
    operation : string
        The operation type (string)
    operands : list of Term
        The operands, all of which must have a numeric
        'value' attribute.

    Returns
    -------
    int, Term
        A result code indicating the extent to which the operation
        could be carried out,
        and a Term representing the result of the evaluation.

    """
    if operation == '+':
        s = 0
        for operand in operands:
            s += operand.value
        return EVALUATE_SUCCESS, Number(s)
    elif operation == '*':
        p = 1
        for operand in operands:
            p *= operand.value
        return EVALUATE_SUCCESS, Number(p)
 #   elif operation == '/':
 #       q = operands[0].value
 #       for k in range(1, len(operands)):
 #           if allow_inexact \
 #               or (isinstance(q, int) and isinstance(operands[k].value, int) and q % operands[k].value == 0):
 #               q //= operands[k].value
 #           else:
 #               return EVALUATE_INCOMPLETE, Term(operation, [Number(q)] + operands[k:])
 #       return EVALUATE_SUCCESS, Number(q)
    elif operation == '^':
        pass # TODO: implement
    else:
        return EVALUATE_UNKNOWN_OPERATOR, Term(operation, operands)


def rearrange_expand(expr, **kwargs):
    """
    Expand a product.

    Parameters
    ----------
    expr : Term
        The product to expand.
    **kwargs : dict
        No keyword arguments supported.

    Returns
    -------
    int, Term
        A result code indicating whether the rearrangement
        could be carried out,
        and a Term representing the result of the rearrangement.

    """
    if expr.operation == '*':
        if len(expr.operands) <= 0:
            return REARRANGE_SUCCESS, Number(1)
        
        if expr.operands[0].operation == '+':
            summands = copy.deepcopy(expr.operands[0].operands)
        else:
            summands = [copy.deepcopy(expr.operands[0])]
        
        for k in range(1, len(expr.operands)):
            if expr.operands[k].operation == '+':
                summands = [Term(OPERATION_PRODUCT,
                                 [copy.deepcopy(s1), copy.deepcopy(s2)]).simplify()
                            for s1, s2 in itertools.product(summands, expr.operands[k].operands)]
            else:
                summands = [Term(OPERATION_PRODUCT,
                                 [copy.deepcopy(s1), copy.deepcopy(expr.operands[k])]).simplify()
                             for s1 in summands]
        
        if len(summands) == 1:
            return REARRANGE_SUCCESS, summands[0]
        else:
            return REARRANGE_SUCCESS, Term(OPERATION_SUM, summands)
    else:
        return REARRANGE_UNSUPPORTED, expr
    
REARRANGEMENT_EXPAND = Rearrangement(name = "expand",
                                     fapply = rearrange_expand,
                                     supported_operations = [
                                             OPERATION_PRODUCT
                                         ])
    
def rearrange_factor(expr, **kwargs):
    """
    Factor out a component from a composite term (sum).

    Parameters
    ----------
    expr : Term
        The term from which a component should be factored.
    **kwargs : dict
        factor : Term
            The term to factor out

    Returns
    -------
    int, Term
        A result code indicating whether the rearrangement
        could be carried out,
        and a Term representing the result of the rearrangement.

    """
    if expr.operation == '+':
        if len(expr.operands) <= 0:
            return REARRANGE_SUCCESS, Number(0)
        
        factor = kwargs['factor']
        invFactor = Term(OPERATION_POWER, [copy.deepcopy(factor), Number(-1)])
        # divide all summands by factor
        summands = [Term(OPERATION_PRODUCT,
                         [copy.deepcopy(s), copy.deepcopy(invFactor)]).simplify() for s in expr.operands]
        # create product term
        return REARRANGE_SUCCESS, Term(OPERATION_PRODUCT,
                                       [copy.deepcopy(factor),
                                        Term(OPERATION_SUM, summands).simplify])
    else:
        return REARRANGE_UNSUPPORTED, expr

REARRANGEMENT_FACTOR = Rearrangement(name = "factor",
                                     fapply = rearrange_factor,
                                     supported_operations = [
                                             OPERATION_SUM
                                         ])