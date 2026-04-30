#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 17 10:45:04 2022

@author: dabelow
"""

import math
import random
import numpy as np
import sympy
import isympy.comterm
from isympy.comterm import ComTerm

#LAST_STEP_EVALUATOR_TASK = -1

class TaskGenerator():
    def __init__(self,
                 task_list = None,
                 shuffle = False):
        self.task_list = task_list
        self.shuffle = shuffle
        
        self.reset()
    
    def generate_sample(self):
        if self.task_list is None or len(self.task_list) <= 0:
            raise RuntimeError("Task generator does not support generating new samples.")
        
        if self.counter >= len(self.task_list):
            self.reset()
        
        task = self.task_list[self.counter]
        self.counter += 1
        return task
        
    def reset(self):
        self.counter = 0
        if self.shuffle:
            # TODO: implement task list shuffle
            pass
        
class IntegerGenerator(TaskGenerator):
    def __init__(self,
                 range_from = 0,
                 range_to = 0):
        TaskGenerator.__init__(self)
        self.range = (range_from, range_to)
        
    def generate_sample(self): # overrides TaskGenerator.generate_sample
        return random.randint(self.range[0], self.range[1] - 1)

class StringGenerator(TaskGenerator):
    def __init__(self,
                 size,
                 symbols):
        TaskGenerator.__init__(self)
        self.size = size
        self.symbols = symbols
        
    def generate_sample(self): # overrides TaskGenerator.generate_sample
        return ''.join(random.choices(self.symbols, k = self.size))

class TaskEvaluator():
    def __init__(self,
                 verbosity = 0):
        self.verbosity = verbosity
        self.reset()
    
    def evaluate(self, environment, **kwargs):
        # should be overridden by specific evaluator implementation
        raise RuntimeError("Task evaluator does not support task evaluation.")
        
    def get_statistics(self):
        # should be overridden by specific evaluator implementation
        raise RuntimeError("Task evaluator does not support statistics.")
        
    def reset(self):
        # should be overridden by specific evaluator
        raise RuntimeError("Task evaluator does not support resetting.")
        
class WalkerEvaluator(TaskEvaluator):
    def __init__(self):
        TaskEvaluator.__init__(self)
        
        
    def evaluate(self, environment, **kwargs): # overrides TaskEvaluator.evaluate
        if environment.get_task() == environment.get_state():
            # reached target
            self.successful_walk_count += 1
            self.excess_step_count += environment.get_num_steps() - abs(environment.get_task() - environment.get_size() // 2)
        self.sample_count += 1
    
    def get_statistics(self): # overrides TaskEvaluator.get_statistics
        stats = {}
        stats['num_samples'] = self.sample_count
        stats['success_rate'] = self.successful_walk_count / self.sample_count
        stats['avg_excess_steps'] = self.excess_step_count / self.successful_walk_count
        return stats
    
    def reset(self): # overrides TaskEvaluator.reset
        self.sample_count = 0
        self.successful_walk_count = 0
        self.excess_step_count = 0
        
class CopyistEvaluator(TaskEvaluator):
    def __init__(self):
        TaskEvaluator.__init__(self)
        
    def evaluate(self, environment, **kwargs): # overrides TaskEvaluator.evaluate
        if environment.get_task() == environment.get_state():
            # task solved
            self.completed_task_count += 1
            self.excess_step_count += environment.get_num_steps() - environment.get_size()
        self.sample_count += 1
        
    def get_statistics(self): # overrides TaskEvaluator.get_statistics
        stats = {}
        stats['num_samples'] = self.sample_count
        stats['success_rate'] = self.completed_task_count / self.sample_count
        if self.completed_task_count > 0:
            stats['avg_excess_steps'] = self.excess_step_count / self.completed_task_count
        else:
            stats['avg_excess_steps'] = math.nan
        return stats
    
    def reset(self): # overrides TaskEvaluator.reset
        self.sample_count = 0
        self.completed_task_count = 0
        self.excess_step_count = 0
    
class EquationEvaluator(TaskEvaluator):
    def __init__(self,
                 supervisor,
                 class_patterns = [],
                 generate_unknown_patterns = False,
                 verbosity = 0):
        TaskEvaluator.__init__(self,
                               verbosity = verbosity)
        
        self.supervisor = supervisor
        self.class_patterns = class_patterns
        self.generate_unknown_patterns = generate_unknown_patterns
        
    def evaluate(self, environment, **kwargs): # overrides TaskEvaluator.evaluate
        isSolved = environment.is_finished()
        requiredSteps = environment.step_count
        
        # classify task
        environment.reset_task()
        #print(f"task evaluator: {environment}")
        taskClass = -1
        for patternIndex, pattern in enumerate(self.class_patterns):
            if pattern.match(environment):
                taskClass = patternIndex
                #print(f"CLASS {taskClass} ({pattern})")
                #if (taskClass != LAST_STEP_EVALUATOR_TASK):
                #    input("Press ENTER to continue")
                break
        if taskClass < 0 and self.generate_unknown_patterns:
            taskClass = len(self.class_patterns)
            self.class_patterns.append(
                    ComEquationPattern.from_environment(environment, symmetrize = True, decode_symbols = True)
                )
            print(f"added new class pattern: {self.class_patterns[-1]}")
        self.task_classes.append(taskClass)
        
        freeVariables = environment.get_state().get_variables()
        isNumeric = len(freeVariables) <= 0 or (len(freeVariables) == 1 and str(freeVariables[0]) == environment.get_variable())
        #print(f"environment: {environment}")
        #print(f"free var: {freeVariables}")
        #print(f"numeric?: {isNumeric}")
        
        # employ supervisor
        try:
            if self.verbosity >= 2:
                print("Supervisor's turn:")
                
            while not environment.is_finished():
                action = self.supervisor.get_next_action(environment)
                if self.verbosity >= 2:
                    print(f"{environment}")
                    print(f"selected action: {environment.get_action(action)}")
                status = environment.step(action)
                self.ideal_return += environment.get_reward(status)
            idealSteps = environment.step_count
            if self.verbosity >= 2:
                print(f"{environment}")
                print(f"Supervisor finished in {idealSteps} steps.")
            
            isIllConditioned = environment.get_state().is_ill_conditioned(environment.get_variable())
        except:
            if self.verbosity >= 2:
                print("Supervisor failed.")
            idealSteps = math.nan
            #isNumeric = None
            isIllConditioned = None
        
        if isSolved:
            self.solved_task_ids.append(self.sample_count)
            self.solved_equations_count += 1
            self.excess_step_count += (requiredSteps - idealSteps)
            self.success_step_count += requiredSteps
            
            if isIllConditioned:
                self.solved_illcond_equations_count += 1
            else:
                self.solved_welldef_equations_count += 1
            
            if isNumeric:
                self.solved_numeric_equations_count += 1
            else:
                self.solved_symbolic_equations_count += 1
        else:
            self.failed_task_ids.append(self.sample_count)
            
                
        self.sample_count += 1
        if isIllConditioned:
            self.illcond_sample_count += 1
        else:
            self.welldef_sample_count += 1
            
        if isNumeric:
            self.numeric_sample_count += 1
        else:
            self.symbolic_sample_count += 1
        
        
    def get_class_patterns(self):
        return self.class_patterns
        
    def get_statistics(self): # overrides TaskEvaluator.get_statistics
        stats = {}
        
        stats['success_ids'] = self.solved_task_ids
        stats['failure_ids'] = self.failed_task_ids
        stats['task_classes'] = self.task_classes
        
        stats['num_samples'] = self.sample_count
        stats['success_rate'] = self.solved_equations_count / self.sample_count
        
        if self.illcond_sample_count > 0:
            stats['success_rate_illcond'] = self.solved_illcond_equations_count / self.illcond_sample_count
        else:
            stats['success_rate_illcond'] = math.nan
            
        if self.welldef_sample_count > 0:
            stats['success_rate_welldef'] = self.solved_welldef_equations_count / self.welldef_sample_count
        else:
            stats['success_rate_welldef'] = math.nan
            
        if self.numeric_sample_count > 0:
            stats['success_rate_numeric'] = self.solved_numeric_equations_count / self.numeric_sample_count
        else:
            stats['success_rate_numeric'] = math.nan
            
        if self.symbolic_sample_count > 0:
            stats['success_rate_symbolic'] = self.solved_symbolic_equations_count / self.symbolic_sample_count
        else:
            stats['success_rate_symbolic'] = math.nan
            
        if self.solved_equations_count > 0:
            stats['avg_excess_steps'] = self.excess_step_count / self.solved_equations_count
            stats['avg_steps_success'] = self.success_step_count / self.solved_equations_count
        else:
            stats['avg_excess_steps'] = math.nan
            stats['avg_steps_success'] = math.nan
            
        stats['ideal_return'] = self.ideal_return
        
        if self.verbosity >= 1:
            print(f"acquired stats: {stats}")
        
        return stats
        
    def reset(self): # overrides TaskEvaluator.reset
        self.sample_count = 0
        self.illcond_sample_count = 0
        self.welldef_sample_count = 0
        self.numeric_sample_count = 0
        self.symbolic_sample_count = 0
        self.solved_equations_count = 0
        self.solved_illcond_equations_count = 0
        self.solved_welldef_equations_count = 0
        self.solved_numeric_equations_count = 0
        self.solved_symbolic_equations_count = 0
        self.ideal_return = 0
        self.success_step_count = 0
        self.excess_step_count = 0
        self.solved_task_ids = []
        self.failed_task_ids = []
        self.task_classes = []
# END class EquationEvaluator

class IntegrationEvaluator(TaskEvaluator):
    def __init__(self,
                 supervisor = None,
                 verbosity = 0):
        TaskEvaluator.__init__(self,
                             verbosity = verbosity)
        self.supervisor = supervisor
        
    def evaluate(self, environment): # overrides TaskEvaluator.evaluate
        isSolved = environment.is_finished()
        isSolvedSymbolically = environment.is_solved_symbolically()
        requiredSteps = environment.step_count
        
        variable = environment.variable
        if isinstance(variable, str):
            variable = sympy.core.symbol.Symbol(variable)
        
        # employ supervisor on same task
        if self.supervisor == "sympy":
            sympyIntegral = sympy.integrate(
                    environment.get_task(),
                    variable
                )
            isSolvedBySupervisor = (len(sympyIntegral.find(sympy.integrals.Integral)) <= 0)
        else:
            # Unknown supervisor
            isSolvedBySupervisor = False
        
        isTrivial = (environment.get_task() == 0)
        
        if isSolved:
            self.solved_integrals_count += 1
            if isSolvedSymbolically:
                self.solved_integrals_symbolically_count += 1
        if isSolvedBySupervisor:
            self.supervisor_solved_integrals_count += 1
        if isTrivial:
            self.trivial_sample_count += 1
        self.sample_count += 1
        
    def get_statistics(self): # overrides TaskEvaluator.get_statistics
        stats = {}
        stats['num_samples'] = self.sample_count
        stats['num_trivial_samples'] = self.trivial_sample_count
        stats['success_rate'] = self.solved_integrals_count / self.sample_count
        stats['success_rate_symbolic'] = self.solved_integrals_symbolically_count / self.sample_count
        stats['success_rate_supervisor'] = self.supervisor_solved_integrals_count / self.sample_count
        
        if self.verbosity >= 1:
            print(f"acquired stats: {stats}")
        
        return stats
        
    def reset(self): # overrides TaskEvaluator.reset
        self.sample_count = 0
        self.trivial_sample_count = 0
        self.solved_integrals_count = 0
        self.solved_integrals_symbolically_count = 0
        self.supervisor_solved_integrals_count = 0
# END class IntegrationEvaluator

class StepEvaluator():
    def __init__(self,
                 verbosity = 0):
        self.verbosity = verbosity
    
    def evaluate(self, environment, **kwargs):
        # should be overridden by specific evaluator implementation
        raise RuntimeError("Task evaluator does not support task evaluation.")
        
    def export_statistics(self, directory, file_name_root):
        # should be overridden by specific evaluator implementation
        raise RuntimeError("Step evaluator does not support statistics.")
        
    def next_task(self, environment):
        # should be overridden by specific evaluator
        raise RuntimeError("Step evaluator does not support next task.")
        
    def reset(self):
        # should be overridden by specific evaluator
        raise RuntimeError("Step evaluator does not support resetting.")
# END class StepEvaluator
        
class TransitionStepEvaluator(StepEvaluator):
    def __init__(self,
                 state_patterns,
                 state_pattern_formatter = None,
                 abort_states = [],
                 generate_unknown_patterns = False,
                 verbosity = 0):
        StepEvaluator.__init__(self, verbosity)
        
        self.state_patterns = state_patterns
        self.state_pattern_formatter = state_pattern_formatter
        self.abort_states = abort_states
        self.generate_unknown_patterns = generate_unknown_patterns
        self.reset()
        
    def abort(self, abort_state):
        index = self.abort_states.index(abort_state)
        if index < 0:
            raise ValueError(f"Unknown abort signal encountered by the transition step evaluator: {abort_state}")
        self.add_transition_record(self.active_pattern_index, len(self.state_patterns) + index, self.steps_since_transition)
        
    def add_transition_record(self, source, target, steps):
        # update statistics for pair (newState, oldState)
        self.avg_steps_by_transition[target, source] = (self.transition_counts[target, source] * self.avg_steps_by_transition[target, source] + steps) / (self.transition_counts[target, source] + 1)
        if steps < self.min_steps_by_transition[target, source]:
            self.min_steps_by_transition[target, source] = steps
        if steps > self.max_steps_by_transition[target, source]:
            self.max_steps_by_transition[target, source] = steps
        
        self.transition_counts[target, source] += 1
        self.visit_counts[target] += 1
        
    def evaluate(self, environment, **kwargs):
        newPatternIndex = self.match_pattern(environment)
        if newPatternIndex < 0:
            raise ValueError(f"Unknown state encountered by the transition step evaluator: {environment}")
        
        self.steps_since_transition += 1
        self.steps_by_state[newPatternIndex] += 1
        
        if newPatternIndex != self.active_pattern_index:
            # transition occurred
            self.add_transition_record(self.active_pattern_index, newPatternIndex, self.steps_since_transition)
            self.active_pattern_index = newPatternIndex
            self.steps_since_transition = 0
        
            
    def export_statistics(self, directory, file_name_root):
        with open(f"{directory}/{file_name_root}-transstats.dat", "w") as file:
            # column headings
            file.write("source\ttarget\tfrequency\tavg_steps\tmin_steps\tmax_steps\n")
            totalOutgoingBySource = self.transition_counts.sum(axis = 0)
            for source in range(len(self.state_patterns)):
                for target in range(len(self.state_patterns) + len(self.abort_states)):
                    if self.transition_counts[target, source] > 0:
                        file.write(f"{source}\t{target}\t{self.transition_counts[target, source] / totalOutgoingBySource[source] : .17f}\t{int(self.avg_steps_by_transition[target, source])}\t{int(self.min_steps_by_transition[target, source])}\t{int(self.max_steps_by_transition[target, source])}\n")
                    
        with open(f"{directory}/{file_name_root}-transstats-patterns.txt", "w") as file:
            file.write("id\tdescription\tname\tclass\tinitial_count\trel_initial_count\tvisits\trel_visits\ttotal_time\trel_total_time\n")
            for patternIndex, pattern in enumerate(self.state_patterns):
                if self.state_pattern_formatter is None:
                    patternName = str(pattern)
                else:
                    patternName = self.state_pattern_formatter(pattern)
                file.write(f"{patternIndex}\t{pattern}\t{patternName}\t{pattern.class_name}\t{self.initial_state_counts[patternIndex]}\t{self.initial_state_counts[patternIndex]/self.initial_state_counts.sum()}\t{self.visit_counts[patternIndex]}\t{self.visit_counts[patternIndex]/self.visit_counts.sum()}\t{self.steps_by_state[patternIndex]}\t{self.steps_by_state[patternIndex]/self.steps_by_state.sum()}\n")
            for abortIndex, abortState in enumerate(self.abort_states):
                file.write(f"{len(self.state_patterns) + abortIndex}\t{abortState}\t{abortState}\t{abortState}\t{self.initial_state_counts[len(self.state_patterns) + abortIndex]}\t{self.initial_state_counts[len(self.state_patterns) + abortIndex] / self.initial_state_counts.sum()}\t{self.visit_counts[len(self.state_patterns) + abortIndex]}\t{self.visit_counts[len(self.state_patterns) + abortIndex]/self.visit_counts.sum()}\t{self.steps_by_state[len(self.state_patterns) + abortIndex]}\t{self.steps_by_state[len(self.state_patterns) + abortIndex]/self.steps_by_state.sum()}\n")
            
        # np.savetxt(
        #     f"{directory}/{file_name_root}-transstats-counts.dat",
        #     self.transition_counts
        # )
        # np.savetxt(
        #     f"{directory}/{file_name_root}-transstats-avg_steps.dat",
        #     self.avg_steps_by_transition
        # )
        # np.savetxt(
        #     f"{directory}/{file_name_root}-transstats-min_steps.dat",
        #     self.min_steps_by_transition
        # )
        # np.savetxt(
        #     f"{directory}/{file_name_root}-transstats-max_steps.dat",
        #     self.max_steps_by_transition
        # )
        
    def match_pattern(self, environment):
        for patternIndex, pattern in enumerate(self.state_patterns):
            if pattern.match(environment):
                return patternIndex
            
        if self.generate_unknown_patterns:
            self.state_patterns.append(
                    ComEquationPattern.from_environment(environment, symmetrize = True, decode_symbols = True)
                )
            print(f"added new state pattern: {self.state_patterns[-1]}")
            
            # adjust record tables
            self.visit_counts = np.insert(self.visit_counts, len(self.state_patterns) - 1, 0)
            self.initial_state_counts = np.insert(self.initial_state_counts, len(self.state_patterns) - 1, 0)
            self.steps_by_state = np.insert(self.steps_by_state, len(self.state_patterns) - 1, 0)
            
            self.transition_counts = np.insert(self.transition_counts, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) - 1),), axis = 0)
            self.transition_counts = np.insert(self.transition_counts, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) + len(self.abort_states)),), axis = 1)
            
            self.avg_steps_by_transition = np.insert(self.avg_steps_by_transition, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) - 1),), axis = 0)
            self.avg_steps_by_transition = np.insert(self.avg_steps_by_transition, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) + len(self.abort_states)),), axis = 1)
            
            self.min_steps_by_transition = np.insert(self.min_steps_by_transition, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) - 1),), axis = 0)
            self.min_steps_by_transition = np.insert(self.min_steps_by_transition, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) + len(self.abort_states)),), axis = 1)
            
            self.max_steps_by_transition = np.insert(self.max_steps_by_transition, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) - 1),), axis = 0)
            self.max_steps_by_transition = np.insert(self.max_steps_by_transition, len(self.state_patterns) - 1, np.zeros((len(self.state_patterns) + len(self.abort_states)),), axis = 1)
            
            return len(self.state_patterns) - 1
        else:
            return -1 # no match
    
    def next_task(self, environment):
        #print(f"step evaluator: {environment}")
        self.active_pattern_index = self.match_pattern(environment)
        #print(f"CLASS {self.active_pattern_index} ({self.state_patterns[self.active_pattern_index]})")
        #global LAST_STEP_EVALUATOR_TASK
        #LAST_STEP_EVALUATOR_TASK = self.active_pattern_index
        if self.active_pattern_index < 0:
            raise ValueError(f"Unknown state encountered by the transition step evaluator: {environment}")
        
        #self.active_initial_pattern_index = self.active_pattern_index
        
        self.visit_counts[self.active_pattern_index] += 1
        self.initial_state_counts[self.active_pattern_index] += 1
        self.steps_by_state[self.active_pattern_index] += 1
        self.steps_since_transition = 0
    
    def reset(self):
        self.visit_counts = np.zeros((len(self.state_patterns) + len(self.abort_states),))
        self.initial_state_counts = np.zeros((len(self.state_patterns) + len(self.abort_states)))
        self.steps_by_state = np.zeros((len(self.state_patterns) + len(self.abort_states)))
        
        self.transition_counts = np.zeros((len(self.state_patterns) + len(self.abort_states), len(self.state_patterns)))
        self.avg_steps_by_transition = np.zeros((len(self.state_patterns) + len(self.abort_states), len(self.state_patterns)))
        self.min_steps_by_transition = np.full((len(self.state_patterns) + len(self.abort_states), len(self.state_patterns)), math.inf)
        self.max_steps_by_transition = np.zeros((len(self.state_patterns) + len(self.abort_states), len(self.state_patterns)))
# END class TransitionStepEvaluator

class StatePattern():
    def __init__(self, class_name = None):
        self.class_name = class_name
    
    def match(self, environment):
        return False
# END class StatePattern

class UnknownStatePattern(StatePattern):
    def __init__(self):
        StatePattern.__init__(self, class_name = "unknown")
        
    def match (self, environment):
        return True

class ComEquationPattern(StatePattern):
    def __init__(self,
                 str_lhs,
                 str_rhs,
                 symmetrize = False,
                 decode_symbols = False,
                 class_name = None):
        StatePattern.__init__(self, class_name = class_name)
        
        self.str_lhs = str_lhs
        self.str_rhs = str_rhs
        self.symmetrize = symmetrize
        self.decode_symbols = decode_symbols
        
    def __str__(self):
        return self.str_lhs + " = " + self.str_rhs + ' (symmetrized)' if self.symmetrize else ''
    
    def match(self, environment):
        eqn = environment.get_state()
        # extract ordered comstr's
        lhsStr = ComEquationPattern.get_comp_str(eqn.get_LHS(), environment = environment, decode_symbols = self.decode_symbols)
        rhsStr = ComEquationPattern.get_comp_str(eqn.get_RHS(), environment = environment, decode_symbols = self.decode_symbols)
        
        return (
                (self.str_lhs == lhsStr and self.str_rhs == rhsStr)
                or
                (self.symmetrize and self.str_lhs == rhsStr and self.str_rhs == lhsStr)
            )
    
    def from_environment(environment,
                      symmetrize = False,
                      decode_symbols = False):
        eqn = environment.get_state()
        lhsStr = ComEquationPattern.get_comp_str(eqn.get_LHS(), environment = environment, decode_symbols = decode_symbols)
        rhsStr = ComEquationPattern.get_comp_str(eqn.get_RHS(), environment = environment, decode_symbols = decode_symbols)
        
        if symmetrize and lhsStr < rhsStr:
            lhsStr, rhsStr = rhsStr, lhsStr
        
        return ComEquationPattern(
                lhsStr,
                rhsStr,
                symmetrize = symmetrize,
                decode_symbols = decode_symbols
            )
        
    def get_comp_str(term, environment = None, decode_symbols = False):
        term = ComTerm.from_sympy(term)
        term.sort_canonically()
        string, comString = term.strcom()
        if decode_symbols:
            string = ComEquationPattern.symbol_decoder(string, comString, environment)
        return string
    
    def symbol_decoder(string, comString, environment):
        decStr = ''
        for s, c in zip(string, comString):
            if s == isympy.comterm.SYMBOL_SYMBOL:
                symbolValue = str(c.arguments)
                if environment.check_is_constant is not None and environment.check_is_constant(symbolValue):
                    # keep generic symbol indicator for generic constants
                    decStr += isympy.comterm.SYMBOL_SYMBOL
                else:
                    # explicitly encoded symbol
                    decStr += symbolValue
            else:
                decStr += s
        return decStr
                
# END class ComEquationPattern

class FunctionalStatePattern(StatePattern):
    def __init__(self,
                 criterion, 
                 name = "<FUNCTIONAL PATTERN>",
                 class_name = None):
        StatePattern.__init__(self, class_name = class_name)
        self.criterion = criterion
        self.name = name
        
    def __str__(self):
        return self.name
        
    def match(self, environment):
        return self.criterion(environment)
# END class FunctionalStatePattern