#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 24 14:06:28 2022

@author: dabelow
"""

import math

import torch

import numpy as np
import sympy

import isympy
import rlenv

from dwutil.configuration import dict_from_file

GLOBCFG = dict_from_file('global_settings.cfg',
                         defaults = {
                                 'show_plots': False
                             })

SUPPORTED_EQUATION_TYPES = ("axb-cint",)

def generate_action_symbol_set(seriesParams):
    if 'equation_type' in seriesParams:
        eqnTypeSplit = seriesParams['equation_type'].split('-')
        eqnClass = eqnTypeSplit[0]
        # if len(eqnTypeSplit) > 1 and eqnTypeSplit[1][0] == 'c':
        #     coeffClass = eqnTypeSplit[1][1:4]
        # else:
        #     coeffClass = "int"
    else:
        eqnClass = 'lin'
        # coeffClass = 'int'
    
    # remove flags
    if eqnClass == "axb" or eqnClass.endswith("lin"):
        eqnClass = "lin"
    elif eqnClass.endswith("quad"):
        eqnClass = "quad"
    
    stackOpList = [
            isympy.comterm.OPERATOR_LOOKUP[sympy.core.add.Add],
            isympy.comterm.OPERATOR_LOOKUP[sympy.core.mul.Mul]
        ]
    if eqnClass != "shift":
        powOp = isympy.comterm.OPERATOR_LOOKUP[sympy.core.power.Pow]
        if 'number_complex' in seriesParams and seriesParams['number_complex']:
            if 'disable_rational_powers' in seriesParams and seriesParams['disable_rational_powers']:
                print("NOTE: using complex coefficients, but no rational powers")
                powOp.fvalid_arguments = isympy.comterm.assertion_pow_on_stack_real
            else:
                powOp.fvalid_arguments = isympy.comterm.assertion_pow_on_stack_complex
        else:
            powOp.fvalid_arguments = isympy.comterm.assertion_pow_on_stack_real
        stackOpList.append(powOp)
        
        if 'disable_pow_on_equation' in seriesParams and seriesParams['disable_pow_on_equation']:
            powOp.fvalid_transformation = isympy.comterm.assertion_pow_on_equation_disabled
        
    actions = rlenv.actions.get_com_stack_action_set(
            num_base = seriesParams['number_base'],
            operator_list = stackOpList,
            is_complex_coeff = 'number_complex' in seriesParams and seriesParams['number_complex'],
            include_random_push = seriesParams.get('action_push_random', False)
        )
    
    symbols = [op.symbol for op in stackOpList]
    
    # equivalence transformations
    actions.append(rlenv.actions.ApplyOnEquation(isympy.comterm.OPERATOR_LOOKUP[sympy.core.add.Add]))
    if eqnClass != "shift":
        actions.append(rlenv.actions.ApplyOnEquation(isympy.comterm.OPERATOR_LOOKUP[sympy.core.mul.Mul]))
        if eqnClass != "lin" or ('action_pow_on_equation' in seriesParams and seriesParams['action_pow_on_equation']):
            actions.append(rlenv.actions.ApplyOnEquation(isympy.comterm.OPERATOR_LOOKUP[sympy.core.power.Pow]))
        # parentheses
        if 'symbols_parentheses_first' in seriesParams and seriesParams['symbols_parentheses_first']:
            symbols = ['(', ')'] + symbols
        else:
            symbols = symbols + ['(', ')']
    
    # state to stack
    if 'old_push_term_convention' in seriesParams and seriesParams['old_push_term_convention']:
        print("NOTE: using deprecated index convention for push-term actions")
        for k in range(-seriesParams['term_size'], seriesParams['term_size']):
            actions.append(rlenv.actions.OldPushTerm(
                    target = k,
                    numbers_only = (eqnClass == "shift")
                ))
    else:
        for k in range(-seriesParams['term_size'], seriesParams['term_size']):
            actions.append(rlenv.actions.PushTerm(
                    target = k,
                    numbers_only = (eqnClass == "shift")
                ))
    # collect terms in variable
    #actions.append(rlenv.actions.RewriteEquation(
    #        name = "collect-all-x",
    #        ftransform = lambda term: sympy.collect(term, sympy.core.symbol.Symbol('x')),
    #        target = None
    #    ))
    # abort
    #actions.append(rlenv.actions.Abort())
    print(f"symbols: {symbols}")
    return actions, symbols

def generate_equation_environment(seriesParams, identifier = None, generator = False):
    actions, symbols = generate_action_symbol_set(seriesParams)

    if 'rewards' in seriesParams:
        rewards = seriesParams['rewards']
    elif 'rewards_file' in seriesParams:
        rewards = dict_from_file(seriesParams['rewards_file'])
    else:
        rewards = {
                # Paper-aligned defaults (Appendix C, solver models)
                'complete': 3,
                'invalid-action': -1,
                'numerical-overflow': 0,
                'stack-overflow': -0.25,
                'stack-penalty': 1,
                'assumptions-penalty': 0.25
            }
    
    if 'equation_parameter' in seriesParams and seriesParams['equation_parameter'] is not None:
        check_is_constant = lambda symbol: symbol.startswith(seriesParams['equation_parameter'])
    else:
        check_is_constant = None
        
    if 'equation_domain_measure' in seriesParams and seriesParams['equation_domain_measure']:
        if seriesParams['equation_domain_measure'] == "algebraic?":
            def __check_equation_domain_algebraic(eqn):
                return eqn.get_LHS().is_polynomial('x') and eqn.get_RHS().is_polynomial('x')
            check_equation_domain = __check_equation_domain_algebraic
        else:
            raise ValueError("Unknown equation domain measure '{seriesParams['equation_domain_measure']}'")
    else:
        check_equation_domain = None
        
    if 'equation_complexity_measure' in seriesParams and seriesParams['equation_complexity_measure']:
        if seriesParams['equation_complexity_measure'] == "pow?":
            powPriority = isympy.comterm.OPERATOR_LOOKUP[sympy.core.power.Pow].priority
            def __assess_equation_complexity_pow(eqn):
                complexity = 1 if eqn.get_highest_operator_priority() <= powPriority else 0
                #print(f"assess equation complexity (pow?): {eqn} -> {complexity}")
                return complexity
            assess_equation_complexity = __assess_equation_complexity_pow
            #assess_equation_complexity = lambda eqn: 1 if eqn.get_highest_operator_priority() <= powPriority else 0
        else:
            raise ValueError("Unknown equation complexity measure '{seriesParams['equation_complexity_measure']}'")
    else:
        assess_equation_complexity = None
        
    if 'equation_finished_measure' in seriesParams and seriesParams['equation_finished_measure']:
        if seriesParams['equation_finished_measure'].startswith("complexity<="):
            targetComplexity = int(seriesParams['equation_finished_measure'][12:])
            def __check_equation_finished(eqn):
                return assess_equation_complexity(eqn) <= targetComplexity
            check_equation_finished = __check_equation_finished
        else:
            raise ValueError("Unknown equation finished measure '{seriesParams['equation_finished_measure']}'")
    else:
        check_equation_finished = None

    
    if generator:
        EnvType = rlenv.envs.EquationGeneratorEnvironment
    else:
        EnvType = rlenv.envs.EquationEnvironment
        
    environment = EnvType(
            identifier = identifier,
            term_size = seriesParams['term_size'],
            eqn = isympy.eqns.ComEquation.from_string('x=1'),
            actions = actions,
            symbols = symbols,
            rewards = rewards,
            variable = seriesParams['variable'] if 'variable' in seriesParams else 'x',
            stack_size = seriesParams['stack_size'],
            number_code = seriesParams['number_code'],
            number_base = seriesParams['number_base'],
            number_scale = seriesParams['number_scale'],
            number_complex = 'number_complex' in seriesParams and seriesParams['number_complex'],
            number_absmax = seriesParams['number_absmax'],
            number_denominator_absmax = seriesParams['number_denominator_absmax'] if 'number_denominator_absmax' in seriesParams else math.inf,
            number_strlenmax = seriesParams['number_strlenmax'] if 'number_strlenmax' in seriesParams else math.inf,
            check_is_constant = check_is_constant,
            check_equation_domain = check_equation_domain,
            assess_equation_complexity = assess_equation_complexity,
            check_equation_finished = check_equation_finished,
            shuffle_terms = seriesParams['shuffle_terms'] if 'shuffle_terms' in seriesParams else False,
            equation_force_cancel = 'equation_force_cancel' in seriesParams and seriesParams['equation_force_cancel'],
            processing_timeout = seriesParams['processing_timeout'] if 'processing_timeout' in seriesParams else 0,
            max_num_branches = seriesParams['equation_max_branches'] if 'equation_max_branches' in seriesParams else math.inf
        )
    
    if generator and 'submission_restrictions' in seriesParams:
        environment.add_submission_restrictions(seriesParams['submission_restrictions'])

    onlineNet = rlenv.networks.D2QNetwork(
            input_dimension = environment.get_state_dimensions(),
            hidden_layers = seriesParams['network_hidden_dimensions'],
            output_dimension = environment.get_num_action_codes(),
            dtype = environment.dtype
        )
    
    return environment, onlineNet

def generate_equation_generator(equation_type, variable = "x", parameter = None):
    if equation_type != "axb-cint":
        raise ValueError(f"Unsupported equation type '{equation_type}'. This project only supports 'axb-cint'.")

    print("Equation generator: integer equations of the form a*x + b = c")
    coeffPattern = isympy.randterm.IntegerPattern(-10, 11)
    coeffNonZeroPattern = isympy.randterm.IntegerPattern(-10, 11, exclusions = [0])
    return isympy.randterm.EquationGenerator(
            eqn_type = isympy.eqns.ComEquation,
            variable = variable,
            lhs_term_generator = isympy.randterm.TermGenerator(
                    f"a*{variable}+b",
                    ['a', 'b'],
                    [coeffNonZeroPattern, coeffPattern]
                ),
            rhs_term_generator = isympy.randterm.TermGenerator(
                    'c',
                    ['c'],
                    [coeffPattern]
                ),
            symmetrize = True
        )

def generate_solution_generator(solution_type = "crat", variable = "x", parameter = None):
    raise ValueError(
        "generate_solution_generator is disabled in this project. "
        "Only direct training/testing for integer equations a*x+b=c is supported."
    )


# def generate_exponential_schedule(decay_time, to_value = 0, from_value = 1, time_scale = 1):
#     scheduleId = f"exp,{decay_time/time_scale}"
#     if to_value != 0 or from_value != 1 or time_scale != 1:
#         scheduleId += f",{to_value}"
#     if from_value != 1 or time_scale != 1:
#         scheduleId += f",{from_value}"
#     if time_scale != 1:
#         scheduleId += f",{time_scale}"
        
#     return Schedule(
#         name = scheduleId,
#         func = lambda t: (from_value - to_value) \
#                     * math.exp(-t / decay_time) \
#                         + to_value
#         )

def get_action_from_code(code):
    if len(code) <= 0:
        raise ValueError("No action code provided.")
    
    if code[0] == 'C':
        # push constant
        return rlenv.actions.PushConstant(sympy.sympify(code[1:]))
    elif code[0] == 'L':
        # apply on equation from left
        return rlenv.actions.ApplyOnEquation(
                isympy.comterm.OPERATOR_LOOKUP_BY_SYMBOL[code[1:]],
                from_right = False
            )
    elif code[0] == 'R':
        # apply on equation from right
        return rlenv.actions.ApplyOnEquation(
                isympy.comterm.OPERATOR_LOOKUP_BY_SYMBOL[code[1:]],
                from_right = True
            )
    elif code[0] == 'S':
        # apply on stack
        return rlenv.actions.ApplyOnStack(
                isympy.comterm.OPERATOR_LOOKUP_BY_SYMBOL[code[1:]]
            )
    else:
        # push term
        return rlenv.actions.PushTerm(
                target = int(code)
            )
