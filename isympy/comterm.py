#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  6 09:22:04 2022

@author: dabelow
"""

import random
import math
from collections import namedtuple
import sympy

import isympy.assume


# OperatorInfo = namedtuple('OperatorInfo',
#                           ('sympy_func', # sympy class of the operator
#                            'symbol',
#                            'alignment', # prefix (<0), infix (0), or postfix (>0)
#                            'priority', # precedence
#                            'commutative',
#                            'valid_transformation', # is valid equivalence transformation with optional stack argument?
#                            'transformation_assumptions', # generate assumptions for the transformation
#                            'valid_arguments', # is operation valid with given arguments?
#                            'arguments_assumptions', # generate assumptions for the arguments
#                            ), 
#                           defaults = (True,
#                                       lambda arg, from_right: True,
#                                       lambda lhs, rhs, op, from_right: [],
#                                       lambda args: True,
#                                       lambda args: [])
#                          )

class OperatorInfo():
    def __init__(self,
                 sympy_func,
                 symbol,
                 alignment,
                 priority,
                 is_commutative = True,
                 fvalid_transformation = None,
                 ftransformation_assumptions = None,
                 fnum_transformation_branches = None,
                 fvalid_arguments = None,
                 foperation_assumptions = None,
                 fneutral_operand = None):
        self.sympy_func = sympy_func
        self.symbol = symbol
        self.alignment = alignment
        self.priority = priority
        self.is_commutative = is_commutative
        
        self.fvalid_transformation = fvalid_transformation
        self.ftransformation_assumptions = ftransformation_assumptions
        self.fnum_transformation_branches = fnum_transformation_branches
        self.fvalid_arguments = fvalid_arguments
        self.foperation_assumptions = foperation_assumptions
        self.fneutral_operand = fneutral_operand
        
    def apply_transformation(self, lhs, rhs, op = None, from_right = True, branch = 0):
        if self.alignment == 0:
            if from_right:
                return self.sympy_func(lhs, op), self.sympy_func(rhs, op)
            else:
                return self.sympy_func(op, lhs), self.sympy_func(op, rhs)
        else:
            return self.sympy_func(lhs), self.sympy_func(rhs)
        
    def is_neutral_operand(self, arg):
        if self.fneutral_operand is None:
            return False
        else:
            return self.fneutral_operand(arg)
        
    def is_valid_arguments(self, args):
        if self.fvalid_arguments is None:
            return True
        else:
            return self.fvalid_arguments(args)
        
    def is_valid_transformation(self, op = None, from_right = True):
        if self.fvalid_transformation is None:
            return True
        else:
            return self.fvalid_transformation(op, from_right)
    
    def get_operation_assumptions(self, args):
        if self.foperation_assumptions is None:
            return []
        else:
            return self.foperation_assumptions(args)
        
    def get_transformation_assumptions(self, lhs, rhs, op = None, from_right = True):
        if self.ftransformation_assumptions is None:
            return []
        else:
            return self.ftransformation_assumptions(lhs, rhs, op, from_right)
        
    def get_num_transformation_branches(self, op, from_right = True):
        if self.fnum_transformation_branches is None:
            return 1
        else:
            return self.fnum_transformation_branches(op, from_right)

class PowOperatorInfo(OperatorInfo):
    def __init__(self,
                 symbol,
                 priority,
                 fvalid_arguments = None):
        OperatorInfo.__init__(self,
                              sympy.core.power.Pow,
                              symbol = symbol,
                              alignment = 0,
                              priority = priority,
                              is_commutative = False,
                              fvalid_arguments = fvalid_arguments)
        
    def _simplify_branched_pow(base, exponent):
        base = sympy.factor(base)
        if base.func == sympy.core.mul.Mul:
            factors = [
                    sympy.powdenest(factor ** exponent, force = True)
                    for factor in base.args
                ]
            return sympy.core.mul.Mul(*factors)
        else:
            return sympy.powdenest(base ** exponent, force = True)
    
    def apply_transformation(self, lhs, rhs, op = None, from_right = True, branch = 0):
        # overrides OperatorInfo.apply_transformation
        if from_right and isinstance(op, sympy.core.numbers.Rational):
            # branch point
            if op.p != 1:
                lhs = lhs ** op.p
                rhs = rhs ** op.p
            rootExponent = sympy.core.numbers.Rational(1, op.q)
            rootPhase = sympy.exp(2 * sympy.pi * sympy.I * branch * rootExponent)
            return PowOperatorInfo._simplify_branched_pow(lhs, rootExponent) * rootPhase, PowOperatorInfo._simplify_branched_pow(rhs, rootExponent) * rootPhase
        else:
            # call super method
            return OperatorInfo.apply_transformation(self, lhs, rhs, op, from_right, branch)
    
    def is_valid_transformation(self, op = None, from_right = True):
        # overrides OperatorInfo.is_valid_transformation
        #print(f"check POW validity: op={op}; from_right={from_right}") #DEBUG
        if self.fvalid_transformation is not None:
            return self.fvalid_transformation(op, from_right)
        
        # TODO: refine
        if from_right:
            if op == 0:
                return False
            if isinstance(op, sympy.core.numbers.Integer):
                return True
            elif isinstance(op, sympy.core.numbers.Rational):
                # only allow pure roots:
                if op.p == 1 or op.p == -1:
                    return True
                else:
                    return False
            else:
                # do not allow symbolic powers
                return False
        else:
            # op is base,
            # equation is exponent
            if op == 0:
                return False
            return True
    
    def get_operation_assumptions(self, args):
        # overrides OperatorInfo.get_operation_assumptions
        op1 = args[0]
        op2 = args[1]
        # TODO: refine
        return [
                isympy.assume.ExcludedValueAssumption(op1, sympy.core.numbers.Integer(0)),
                isympy.assume.ExcludedValueAssumption(op2, sympy.core.numbers.Integer(0))
            ]
    
    def get_transformation_assumptions(self, lhs, rhs, op = None, from_right = True):
        # override OperatorInfo.get_transformation_assumptions
        #print(f"get POW assumptions: op={op}; from_right={from_right}") #DEBUG
        # TODO: refine
        if from_right:
            if op <= 0:
                return [
                        isympy.assume.ExcludedValueAssumption(lhs, sympy.core.numbers.Integer(0)),
                        isympy.assume.ExcludedValueAssumption(rhs, sympy.core.numbers.Integer(0))
                    ]
            else:
                return []
        else:
            return [ isympy.assume.ExcludedValueAssumption(op, sympy.core.numbers.Integer(0)) ]
    
    def get_num_transformation_branches(self, op, from_right = True):
        # overrides OperatorInfo.get_num_transformation_branches
        if from_right and isinstance(op, sympy.core.numbers.Rational):
            return op.q
        else:
            return 1
# END class PowOperatorInfo

def __add_neutral(arg):
    return arg == 0

def __mul_valid_on_equation(arg, from_right):
    return arg != 0

def __mul_assumptions_on_equation(lhs, rhs, factor, from_right):
    return [ isympy.assume.ExcludedValueAssumption(factor, sympy.core.numbers.Integer(0)) ]

def __mul_neutral(arg):
    return arg == 1

def assertion_pow_on_stack_real(args, max_exponent = 4):
    op1 = args[0]
    op2 = args[1]
    #print(f"can apply [{op1}]^[{op2}]? -> {(op2.is_integer and op2 != 0 and abs(op2) < 5 and op1 != 0)}")
    return (op2.is_number and op2.is_integer and op2 != 0 and abs(op2) <= max_exponent and op1 != 0)

def assertion_pow_on_stack_complex(args, max_exponent = 4):
    op1 = args[0]
    op2 = args[1]
    #return (op2.is_integer and op2 != 0 and abs(op2) < 5 and op1 != 0)
    return (op2.is_number and op2.is_rational and op2 != 0 and abs(op2) <= max_exponent and op1 != 0)

def assertion_pow_on_equation_disabled(op, from_right = True):
    return False
        
OPERATOR_LIST = [
        OperatorInfo(sympy_func = sympy.core.add.Add,
                     symbol = '+',
                     alignment = 0,
                     priority = 100,
                     is_commutative = True,
                     fneutral_operand = __add_neutral),
        OperatorInfo(sympy_func = sympy.core.mul.Mul,
                     symbol = '*',
                     alignment = 0,
                     priority = 50,
                     is_commutative = True,
                     fvalid_transformation = __mul_valid_on_equation,
                     ftransformation_assumptions = __mul_assumptions_on_equation,
                     fneutral_operand = __mul_neutral),
        PowOperatorInfo(
                     symbol = '^',
                     priority = 10,
                     fvalid_arguments = assertion_pow_on_stack_complex
                    )
    ]

OPERATOR_LOOKUP = {}
OPERATOR_LOOKUP_BY_SYMBOL = {}
for op in OPERATOR_LIST:
    OPERATOR_LOOKUP[op.sympy_func] = op
    OPERATOR_LOOKUP_BY_SYMBOL[op.symbol] = op
    
SYMBOLS = []
# parentheses
SYMBOLS += ['(', ')']
# operators
for op in OPERATOR_LIST:
    SYMBOLS.append(op.symbol)

DIGIT_SYMBOLS = []    
# digits
for n in range(10):
    DIGIT_SYMBOLS.append(str(n))
# fraction slash
DIGIT_SYMBOLS.append('/')
# negative sign
DIGIT_SYMBOLS.append('-')
    
NUMBER_SYMBOL = '#'
REAL_NUMVAL_SYMBOL = 'R'
IMAG_NUMVAL_SYMBOL = 'I'
SYMBOL_SYMBOL = '@'

class ComTerm():
    """
        Representation of a SymPy expression expr whose string
        representation can be commented and linked with
        a tree representation.
        Here, self.operator is the top-level operator or
        SymPy class of the expression (usually expr.func),
        while self.arguments stores the children or
        SymPy arguments (usually expr.args). Atomic SymPy
        expressions have a None "operator" and itself as
        "arguments" (i.e., self.arguments = expr).
    """
    def __init__(self,
                 arguments,
                 operator = None,
                 resolve_digits = False):
        self.operator = operator
        self.arguments = arguments
        
        # check if term is composite and arguments commute
        if self.operator is not None:
            opInfo = OPERATOR_LOOKUP[self.operator]
            if opInfo.is_commutative:
                # collect numerical arguments
                numArgs = []
                nonNumArgs = []
                for arg in self.arguments:
                    if arg.is_number:
                        numArgs.append(arg)
                    else:
                        nonNumArgs.append(arg)
                
                if len(numArgs) >= 2:
                    numColl = ComTerm(sympy.simplify(self.operator(*[numArg.to_sympy() for numArg in numArgs])))
                    if len(nonNumArgs) >= 1:
                        if opInfo.is_neutral_operand(numColl.arguments):
                            # ignore numerical operand
                            if len(nonNumArgs) >= 2:
                                self.arguments = nonNumArgs
                            else:
                                # reduce term to only non-numerical argument
                                self.operator = nonNumArgs[0].operator
                                self.arguments = nonNumArgs[0].arguments
                        else:
                            self.arguments = [numColl] + nonNumArgs
                    else:
                        self.operator = None
                        self.arguments = numColl.to_sympy()
        
        # determine if term is numeric and/or real-valued
        # and register as parent with arguments if composite
        if self.operator is not None:
            self.is_number = True # default; will be changed to False below if any child is not a number
            self.is_real = True # default; will be changed to False below if any child is not real-valued
            self.is_symbol = False
            # register self as parent
            for argIndex, arg in enumerate(self.arguments):
                arg.parent = self
                arg.parent_index = argIndex
                if not arg.is_number:
                    self.is_number = False
                if not arg.is_real:
                    self.is_real = False
        else:
            self.is_number = self.arguments.is_number
            self.is_symbol = self.arguments.is_symbol
            if self.is_number:
                # via sympy assumptions system
                # (tends to hang up)
                #self.is_real = self.arguments.is_real
                # dirty numerical alternative
                nval = self.arguments.evalf(chop = True)
                self.is_real = ( not isinstance(nval, complex) or abs(nval.imag) < 1.0e-12 )
            else:
                self.is_real = None # currently no support for domain assumptions on symbols
            if self.is_number and not self.is_real:
                # expensive simplification of complex numbers;
                # other strategies?
                self.arguments = sympy.expand_complex(self.arguments)
                #self.arguments = sympy.expand_complex(sympy.simplify(self.arguments))
        self.parent = None
        self.parent_index = -1
        
        self.resolve_digits = resolve_digits
        
        # private variables
        self.__sympy_repr = None # not evaluated
    
    def __copy__(self):
        # shallow copy, unattached (no parent)
        return ComTerm.from_sympy(self.to_sympy())
    
    def __len__(self):
        s, c = self.strcom()
        return len(s)
    
    def __str__(self):
        if self.operator is None:
            baseStr = str(self.arguments)
            if self.arguments.is_Number or self.arguments.is_Symbol:
                return baseStr
            else:
                return '[' + baseStr + ']'
        else:
            s, c = self.strcom()
            #print(f"base: {s}")
            
            replSymbols = [SYMBOL_SYMBOL]
            if not self.resolve_digits:
                replSymbols.append(NUMBER_SYMBOL)
            
            # replace selected symbols by the underlying values
            if len(replSymbols) > 0:
                replStr = ''
                lastSymbolEndIndex = 0
                
                def findNextSymbolStartIndex(lastEndIndex = 0):
                    nextStartIndex = -1
                    for replSymbol in replSymbols:
                        nextCandidate = s.find(replSymbol, lastEndIndex)
                        if nextCandidate >= 0 and (nextStartIndex < 0 or nextCandidate < nextStartIndex):
                            nextStartIndex = nextCandidate
                    return nextStartIndex
                    
                nextSymbolStartIndex = findNextSymbolStartIndex()
                while nextSymbolStartIndex >= 0:
                    symStr = str(c[nextSymbolStartIndex])
                    replStr += s[lastSymbolEndIndex:nextSymbolStartIndex] + symStr
                    lastSymbolEndIndex = nextSymbolStartIndex + 1
                    nextSymbolStartIndex = findNextSymbolStartIndex(lastSymbolEndIndex)
                    
                replStr += s[lastSymbolEndIndex:]
                return replStr
            else:
                return s
    
    def get_highest_priority_operator_info(self):
        """
        Get operator information of the highest-priority
        operator occurring in any of the expression's (sub)terms,
        i.e., find the most-binding operator.
        Note that "high priority" means a *low* value of the
        OperatorInfo.priority attribute.

        Returns
        -------
        OperatorInfo
            The operator info of the highest-priority operator
            or None if the term is atomic.

        """
        if self.operator is None:
            return None
        else:
            topPrioOpInfo = OPERATOR_LOOKUP[self.operator]
            
            # cycle arguments to checker for higher priority terms
            for arg in self.arguments:
                argTopPrioOpInfo = arg.get_highest_priority_operator_info()
                if argTopPrioOpInfo is not None and argTopPrioOpInfo.priority < topPrioOpInfo.priority:
                    topPrioOpInfo = argTopPrioOpInfo
            return topPrioOpInfo
    
    def get_term(self, offset):
        """
        Find the term associated with the symbol at the
        specified offset.

        Parameters
        ----------
        offset : int
            position in the expression's string representatino

        Raises
        ------
        IndexError
            if the offset is invalid (out of bounds)

        Returns
        -------
        ComTerm
            The term associated with the symbol at the
            specified offset.

        """
        s, c = self.strcom()
        if 0 <= offset and offset < len(c):
            return c[offset]
        else:
            raise IndexError(f"The specified offset ({offset}) is invalid for an expression consisting of {len(c)} symbols.")
    
    def limit_number_strlen(self, strlenmax):
        if self.operator is None:
            if self.is_number:
                strrepr = str(self)
                if len(strrepr) > strlenmax:
                    print(f"replacing '{strrepr[0:int(strlenmax)]}...'") # DEBUG
                    self.arguments = self.arguments.evalf(chop = True)
                    print(f"by '{self}'") # DEBUG
        else:
            for arg in self.arguments:
                arg.limit_number_strlen(strlenmax)
    
    def limit_rational_denominator(self, denom_absmax):
        if self.operator is None:
            if isinstance(self.arguments, sympy.core.numbers.Rational) and self.arguments.q > denom_absmax:
                #print(f"    replacing rational expression {self.arguments} by its floating-point approximation {self.arguments.evalf()}")
                self.arguments = self.arguments.evalf()
        else:
            for arg in self.arguments:
                arg.limit_rational_denominator(denom_absmax)
    
    def print_hierarchy(self):
        string, com = self.strcom()
        print(f"hierarchy for '{string}':")
        for k, (s, c) in enumerate(zip(string, com)):
            print(f"    [{k:3}] {s} ~ {c}") 
    
    def shuffle(self):
        if self.operator is not None:
            for arg in self.arguments:
                arg.shuffle()
            
            if len(self.arguments) > 1 and OPERATOR_LOOKUP[self.operator].is_commutative:
                random.shuffle(self.arguments)
    
    def sort_canonically(self):
        if self.operator is not None:
            for arg in self.arguments:
                arg.sort_canonically()
            
            if len(self.arguments) > 1 and OPERATOR_LOOKUP[self.operator].is_commutative:
                #print("sort arguments:")
                #for arg in self.arguments:
                #    print(f"    {arg}: num?={arg.is_number}")
                def __canonical_key(arg):
                    if arg.is_number:
                        return 0
                    elif arg.operator is None:
                        return 1
                    else:
                        return 2
                def __strcom_key(arg):
                    if arg.is_symbol:
                        return str(arg.arguments)
                    else:
                        return arg.strcom()[0]
                self.arguments.sort(key = __strcom_key)
                #print("sorted:")
                #for arg in self.arguments:
                #    print(f"    {arg}: num?={arg.is_number}")
                
    
    def strcom(self):
        if self.operator is None:
            # atomic expression
            if not self.resolve_digits and self.arguments.is_number:
                string = NUMBER_SYMBOL
            elif isinstance(self.arguments, sympy.core.symbol.Symbol):
                string = SYMBOL_SYMBOL
            else:
                string = str(self.arguments)
            #print(f"atomic cast: '{self.arguments}' to '{string}'")
            return string, [self for k in range(len(string))]
        else:
            opInfo = OPERATOR_LOOKUP[self.operator]
            if opInfo.alignment < 0: # prefix operator
                argString, argCom = self.arguments.strcom()
                if self.arguments.operator is not None and OPERATOR_LOOKUP[self.arguments.operator].priority >= opInfo.priority:
                    argString = '(' + argString + ')'
                    argCom = [self.arguments] + argCom + [self.arguments]
                return opInfo.symbol + argString, [self] + argCom
            elif opInfo.alignment > 0: # postfix operator
                argString, argCom = self.arguments.strcom()
                if self.arguments.operator is not None and OPERATOR_LOOKUP[self.arguments.operator].priority >= opInfo.priority:
                    argString = '(' + argString + ')'
                    argCom = [self.arguments] + argCom + [self.arguments]
                return argString + opInfo.symbol, argCom + [self]
            else: # infix operator
                #print(f"infix cast: operator {opInfo.symbol} with {len(self.arguments)} arguments")
                string = ''
                com = []
                for argIndex, arg in enumerate(self.arguments):
                    argString, argCom = arg.strcom()
                    if arg.operator is not None and OPERATOR_LOOKUP[arg.operator].priority >= opInfo.priority:
                        argString = '(' + argString + ')'
                        argCom = [arg] + argCom + [arg]
                    if argIndex > 0:
                        string += opInfo.symbol
                        com += [self]
                    #print(f"arg {argIndex}: '{arg}' to '{argString}'")
                    string += argString
                    com += argCom
                return string, com
            
    def to_sympy(self, evaluate = False):
        if self.operator is None:
            # atomic expression, 'arguments' is SymPy object
            return self.arguments
        elif self.__sympy_repr is not None:
            # previously computed SymPy expression available
            return self.__sympy_repr
        else:
            sympyArgs = [arg.to_sympy(evaluate = evaluate) for arg in self.arguments]
            self.__sympy_repr = self.operator(*sympyArgs, evaluate = evaluate)
            return self.__sympy_repr
    
    def from_sympy(expr, parent = None, simplify = False):
        if isinstance(expr, str):
            expr = sympy.sympify(expr)
            
        if simplify:
            expr = sympy.simplify(expr)
            
        if expr.is_number:
            # numeric expression (atomic or composite)
            #if not simplify:
            #    # always simplify pure numerical expressions
            #    expr = sympy.simplify(expr)
            return ComTerm(expr,
                           operator = None)
        elif len(expr.args) > 0:
            # composite expression
            return ComTerm(arguments = [ComTerm.from_sympy(arg) for arg in expr.args],
                           operator = expr.func)
        else:
            # non-numeric atomic expression
            return ComTerm(expr,
                           operator = None)
    
