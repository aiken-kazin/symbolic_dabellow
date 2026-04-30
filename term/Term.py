#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 23 16:34:43 2021

@author: dabelow
"""

import copy

import term
from term import Operation, OPERATION_TYPE_INFIX, OPERATION_TYPE_PREFIX, OPERATION_TYPE_POSTFIX

class Term():
    def __init__(self,
                 operation = None,
                 operands = [],
                 parent = None):
        self.operation = operation
        self.operands = operands
        for operand in self.operands:
            operand.parent = self
        self.parent = parent
        
    def __copy__(self):
        return Term(operation = self.operation,
                    operands = copy.copy(self.operands),
                    parent = None)
    
    def __deepcopy__(self, memo):
        return Term(operation = self.operation,
                    operands = copy.deepcopy(self.operands, memo),
                    parent = None)
        
    def __str__(self):
        s, cterms = self.get_commented_string()
        return s
        
    def get_commented_string(self):
        """
        Generate a string representation of the term along with
        an array that references, for every character within
        the string representation, the associated sub-term.

        Returns 
        -------
        str, list
            A tuple of the string representation and
                the reference array

        """
        if self.operation is None:
            return "[??]", [self, self, self, self]
        
        sTerm = ""
        cTerm = []
        
        if self.operation.display_type == OPERATION_TYPE_INFIX:
            sOp, cOp = self.operands[0].get_commented_string()
            if Operation.get_priority(self.operation) <= Operation.get_priority(self.operands[0].operation):
                sTerm = "(" + sOp + ")"
                cTerm = [self.operands[0]] + cTerm + [self.operands[0]]
            else:
                sTerm = sOp
                cTerm = cOp
            
            for k in range(1, len(self.operands)):
                sTerm += str(self.operation)
                cTerm += [self]
                
                sOp, cOp = self.operands[k].get_commented_string()
                if Operation.get_priority(self.operation) <= Operation.get_priority(self.operands[k].operation):
                    sTerm += "(" + sOp + ")"
                    cTerm += [self.operands[k]] + cOp + [self.operands[k]]
                else:
                    sTerm += sOp
                    cTerm += cOp
        else:
            sOp, cOp = self.operands[0].get_commented_string()
            if len(self.operands) > 1:
                sTerm += "(" + sOp
                cTerm += [self] + cOp
                
                for k in range(1, len(self.operands)):
                    sOp, cOp = self.operands[k].get_commented_string()
                    sTerm += "," + sOp
                    cTerm += [self] + cOp
                    
                sTerm += ")"
                cTerm += [self]
            else:
                sTerm += sOp
                cTerm += cTerm
            if self.operation.display_type == OPERATION_TYPE_PREFIX:
                sTerm = str(self.operation) + sTerm
                cTerm = [self] + cTerm
            else:
                sTerm = sTerm + str(self.operation)
                cTerm = cTerm + [self]
            
        return sTerm, cTerm
        
        
    def is_atomic(self):
        return (self.operation is None)
        
    def is_numeric(self):
        for operand in self.operands:
            if not operand.is_numeric():
                return False
        return True
    
    def simplify(self):
        """
        Performs basic algebraic simplification
        of the present term, namely
          * recursively simplify all operands,
          * collect (combine) numerical values where possible.

        Returns 
        -------
        Term
            A mathematically equivalent, but possibly 
                simplified version of itself
        """
        if self.is_atomic():
            return self
        else:
            # simplify all operands
            allOperands = []
            numOperands = [] # numeric operands
            symOperands = [] # (partially) symbolic operands
            for operand in self.operands:
                simplOp = operand.simplify()
                #print(f"Simplified: {operand} to {simplOp}")
                
                # check if trees can be merged
                # due to associativity
                if self.operation.is_associative and self.operation == simplOp.operation:
                    for subOp in simplOp.operands:
                        if subOp.is_numeric():
                            numOperands.append(subOp)
                        else:
                            symOperands.append(subOp)
                        allOperands.append(subOp)
                else:
                    if simplOp.is_numeric():
                        numOperands.append(simplOp)
                    else:
                        symOperands.append(simplOp)
                    allOperands.append(simplOp)
            
            if self.operation.is_commutative or len(symOperands) <= 0:
                # collect/evaluate numerical operands
                # if supported by operation
                status, numResult = term.evaluate_numerics(self.operation, numOperands)
                if status < 0:
                    print(f"Error [{status}]: Failed to collect numeric terms for operation '{self.operation}'.")
                    return self
                else:
                    if len(symOperands) <= 0:
                        return numResult
                    else:
                        return Term(self.operation, symOperands + [numResult])
            else:
                return Term(self.operation, allOperands)
    
    
# end of class definition 'Term'
