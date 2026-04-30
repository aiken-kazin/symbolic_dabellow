#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 24 14:00:11 2021

@author: dabelow
"""

import sympy

def sympy_to_polish(expr):
    if len(expr.args) > 0:
        # composite expression
        cTerm = []
        
        cTerm += [expr.func]
        
        for arg in expr.args:
            cOp = sympy_to_polish(arg)
            cTerm += cOp
        
        cTerm += [None]
        
        return cTerm
    else:
        # atomic expression
        return [expr]

SYMBOLS = [
        '#', # number
        '_', # unknown data type
        '+',
        '*',
        '^',
        '?', # unsupported function
        '.' # end of composite term
    ]

def polish_to_str(c):
    sTerm = ""
    for cOp in c:
        if cOp is None:
            sTerm += "."
        elif isinstance(cOp, type):
            if cOp == sympy.core.add.Add:
                sTerm += '+'
            elif cOp == sympy.core.mul.Mul:
                sTerm += '*'
            elif cOp == sympy.core.power.Pow:
                sTerm += '^'
            else:
                # unsupported function
                sTerm += '?'
        elif isinstance(cOp, sympy.core.numbers.Number):
            sTerm += '#'
        elif isinstance(cOp, sympy.core.symbol.Symbol):
            sTerm += str(cOp)[0]
        else:
            # unsupported data type
            sTerm += '_'
    return sTerm

def polish_to_sympy(c, offset = 0):
    if offset >= len(c):
        return None, offset
    if isinstance(c[offset], type):
        # composite expression
        # collect arguments
        func = c[offset]
        offset += 1
        args = []
        while offset < len(c) and c[offset] is not None:
            arg, offset = polish_to_sympy(c, offset)
            if arg is None:
                raise(TypeError("Missing argument for operation {c} at position {offset} in the Polish chain"))
            else:
                args.append(arg)
        if c[offset] is not None:
            raise(TypeError("Missing end-of-argument-list indicator ('None')"))
        offset += 1
        return func(*args, evaluate = False), offset
    else:
        return c[offset], offset + 1

def print_polish_tree(c):
    s = polish_to_str(c)
    print(f"tree for {s}:")
    for ch, ex in zip(s, c):
        print(f"    {ch} ~ {ex}")
        if ch == '?':
            print(f"        {type(ex)}")