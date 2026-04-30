#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interface to SymPy

Created on Fri Dec 24 11:48:25 2021

@author: Lennart Dabelow
"""

import sympy
SYMPY_NEGATIVE_ONE = sympy.core.numbers.Integer(-1)

import isympy.assume
import isympy.comterm
import isympy.polish

import isympy.eqns
import isympy.integrals

import isympy.transform
import isympy.randterm

