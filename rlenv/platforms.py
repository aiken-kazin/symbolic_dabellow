#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan  5 15:51:59 2022

@author: dabelow
"""

import copy
import itertools
import random
import math
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import torch

import rlenv.networks
from rlenv.replay import ReplayMemory, ReplayTransition, \
                         MonitoringReplayMemory, \
                         PrioritizedReplayMemory, \
                         RankReplayMemory, \
                         SumTreeReplayMemory, \
                         PrioritizedReplayTransition
from rlenv.lookahead import LookaheadNode
import rlenv.monitors
from rlenv.util import Schedule

from dwutil.conversion import list_from_str

EVAL_SUCCESS = 0
EVAL_ERROR = -1
EVAL_NAN = -2

class D2QPlatform():
    """
        A platform for reinforcement learning using
        neural networks with the deep-Q algorithm and its
        variants.
        
        Key components are:
          * self.environment (rlenv.envs.Environment):
              the environment the reinforcement learning
              agent lives in;
          * self.network (rlenv.networks.D2QNetwork):
              the neural network modeling the Q function,
              i.e., a function approximator that maps
              environment states to action values;
          * self.task_generator (rlenv.tasks.TaskGenerator):
              a generator for initial conditions of the
              environment used during training; the tasks
              may either be generated (randomly) "on the fly"
              or drawn from a training data set.
              
        Several specifications of the algorithm are possible:
          * self.use_double_q_learning (bool):
              whether or not to use "Double Deep Q-Learning,"
              cf. van Hasselt, Guez, Silver (2016)
          * self.use_wang_loss_extension (bool):
              whether or not to use "Convergent Deep
              Q-Learning," cf. Wang, Ueda (2022)
          * self.mask_invalid_actions (bool):
              whether or not to prevent the agent explicitly
              from choosing invalid actions
          * self.replay_memory (rlenv.replay.ReplayMemory):
              the storage for observed transitions from which
              batches are drawn during training;
              see associated documentation for details
          * self.target_update_skip (int):
              the number of training epochs
              between updates of the target network
          * self.target_update_fraction (float):
              weight for how much the target network
              parameters should be updated in the direction
              of the online network parameters on designated
              target updates (i.e., any value <1 leads to a
              "soft update")
          * self.greediness_schedule (int -> float):
              map that assigns a "nongreediness" (epsilon)
              to a training epoch; epsilon is the
              probability for exploration (random action
              selection) at that epoch
          * self.supervisor_share_schedule (int -> float):
              map that assigns a probability to query the
              supervisor (self.supervisor) for the next action
              to a training epoch
        
        Training hyperparameters include:
          * self.loss_function (torch.nn.Loss):
              the function quantifying deviations between
              the current estimates and the targets of the
              Q function;
          * self.discount_rate (float)
          * self.learning_rate (float)
          * self.batch_size (float)
          * self.gradient_type (str)
          * self.gradient_momentum (float)
          * self.weight_decay (float)
          * self.episode_max_num_epochs (int):
              the maximum number of epochs per episode
          * self.steps_per_epoch (int):
              the number of steps to take during each
              training epoch, which is the number of new
              transitions that will be added to the replay
              memory
    """
    def __init__(self,
                 environment,
                 network,
                 task_generator,
                 loss_function,
                 use_wang_loss_extension = False,
                 discount_rate = 0.95,
                 replay_memory_size = 10000,
                 min_replay_memory_size = None,
                 replay_force_last_transitions = False,
                 use_experience_prioritization = None,
                 experience_prioritization_alpha = 0.5,
                 experience_prioritization_beta = 0.5,
                 steps_per_epoch = 1,
                 target_update_skip = 10,
                 target_update_fraction = 1,
                 use_double_q_learning = False,
                 max_num_epochs = 100,
                 batch_size = 1000,
                 gradient_type = 'sgd',
                 learning_rate = 0.001,
                 adap_learning_rate_min = 0.001,
                 adap_learning_rate_max = 0.001,
                 adap_learning_rate_exp = 1.0,
                 episode_log_size = 100,
                 use_episode_log_history = True,
                 gradient_momentum = 0,
                 gradient_denominator_momentum = 0.99,
                 gradient_denominator_min = 1.0e-8,
                 gradient_adam_betas = (0.9, 0.999),
                 weight_decay = 0,
                 greedy_action_sampling = True,
                 greediness_schedule = None,
                 adap_greediness_min = 0,
                 adap_greediness_max = 1,
                 adap_greediness_exp = 1,
                 supervisor = None,
                 supervisor_share_schedule = None,
                 mask_invalid_actions = False,
                 use_lookahead_tree = False,
                 lookahead_width = 0,
                 lookahead_depth = 1,
                 lookahead_frequency = 1,
                 lookahead_collapse_threshold = 0,
                 singular_actions = [],
                 singular_action_test_rate = 1.0,
                 device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 num_cpu_threads = 1,
                 record_action_statistics = True,
                 record_successful_episodes = False,
                 monitor_success_transitions = False,
                 monitor_singular_transitions = False,
                 monitor_all_transitions = False,
                 transition_monitor_frequency = 1,
                 transition_monitor_count = 0,
                 action_monitors = [],
                 verbosity = 0):
        self.environment = environment # learning environment
        self.online_network = network.to(device)
        self.dtype = self.online_network.dtype
        self.target_network = copy.copy(self.online_network).to(device)
        if verbosity >= 1:
            print(f"network parameters: {self.target_network.count_parameters()}")
            
        self.task_generator = task_generator
        
        self.loss_function = loss_function
        self.use_wang_loss_extension = use_wang_loss_extension
        
        print(f"XP: {use_experience_prioritization}")
        
        self.gradient_type = gradient_type.lower()
        self.gradient_momentum = gradient_momentum
        self.weight_decay = weight_decay
        
        if isinstance(learning_rate, str) and learning_rate.startswith('adaptive:'):
            self.adap_learning_rate = learning_rate[9:]
        else:
            learning_rate = float(learning_rate)
            
            self.adap_learning_rate = None
        print(f"adap_learning_rate: {self.adap_learning_rate}")
        if self.adap_learning_rate:
            self.adap_learning_rate_min = adap_learning_rate_min
            self.adap_learning_rate_max = adap_learning_rate_max
            self.adap_learning_rate_exp = adap_learning_rate_exp
            learning_rate = adap_learning_rate_max
            
        if self.gradient_type == 'rmsprop':
            self.gradient_denominator_momentum = gradient_denominator_momentum
            self.gradient_denominator_min = gradient_denominator_min
            self.optimizer = torch.optim.RMSprop(
                    self.online_network.parameters(),
                    lr = learning_rate,
                    momentum = gradient_momentum,
                    alpha = gradient_denominator_momentum,
                    eps = gradient_denominator_min,
                    weight_decay = weight_decay
                )
        elif self.gradient_type == 'adam':
            self.gradient_adam_betas = gradient_adam_betas
            self.optimizer = torch.optim.Adam(
                    self.online_network.parameters(),
                    lr = learning_rate,
                    betas = gradient_adam_betas,
                    eps = gradient_denominator_min,
                    weight_decay = weight_decay
                )
        else: # default: SGD
            self.optimizer = torch.optim.SGD(
                    self.online_network.parameters(),
                    lr = learning_rate,
                    momentum = gradient_momentum,
                    weight_decay = weight_decay
                )
        
        self.discount_rate = discount_rate
        self.use_experience_prioritization = use_experience_prioritization
        if self.use_experience_prioritization:
            if self.loss_function.reduction != 'none':
                raise ValueError(f"Invalid platform configuration: Prioritized experience replay requires a loss function with reduction='none', but the provided loss has reduction='{self.loss_function.reduction}'.")
            if self.use_experience_prioritization == "proportional":
                self.replay_memory = SumTreeReplayMemory(
                        size = replay_memory_size,
                        alpha = experience_prioritization_alpha,
                        beta = experience_prioritization_beta,
                        dtype = self.dtype,
                        device = device
                    )
            else:
                self.replay_memory = RankReplayMemory(size = replay_memory_size,
                    num_segments = batch_size,
                    alpha = experience_prioritization_alpha,
                    beta = experience_prioritization_beta,
                    dtype = self.dtype,
                    device = device)
        else:
            if monitor_all_transitions:
                self.replay_memory = MonitoringReplayMemory(
                        size = replay_memory_size,
                        sample_size = transition_monitor_count,
                        include_last_transitions = steps_per_epoch if replay_force_last_transitions else 0
                    )
            else:
                self.replay_memory = ReplayMemory(
                        size = replay_memory_size,
                        include_last_transitions = steps_per_epoch if replay_force_last_transitions else 0
                    )
        if min_replay_memory_size is None:
            self.min_replay_memory_size = batch_size
        else:
            self.min_replay_memory_size = min_replay_memory_size
        self.steps_per_epoch = steps_per_epoch
        
        self.mask_invalid_actions = mask_invalid_actions
        self.environment.check_operation_validity = not mask_invalid_actions
        
        
        self.target_update_skip = target_update_skip
        self.target_update_fraction = target_update_fraction
        self.__update_target()
        
        self.use_double_q_learning = use_double_q_learning
        
        self.training_epoch_count = 0
        self.training_acc_loss = 0
        self.total_return = 0
        self.solved_tasks_count = 0
        
        self.episode_count = 0
        self.episode_max_num_epochs = max_num_epochs # maximum number of epochs per episode
        
        self.greedy_action_sampling = greedy_action_sampling
        self.adap_greediness = None
        if greediness_schedule is None:
            self.greediness_schedule = Schedule("const,0.9", lambda t: 0.9)
        elif isinstance(greediness_schedule, str) and greediness_schedule.startswith('adaptive:'):
            self.adap_greediness = greediness_schedule[9:]
            self.adap_greediness_min = adap_greediness_min
            self.adap_greediness_max = adap_greediness_max
            self.adap_greediness_exp = adap_greediness_exp
            self.greediness_schedule = lambda t: adap_greediness_min
        else:
            self.greediness_schedule = greediness_schedule
        print(f"adap_greediness: {self.adap_greediness}")

        # Always initialize optional logs; they are conditionally populated below.
        self.episode_log = None
        self.episode_log_history = None
        self.episode_log_history_step = 0
        self.fooled_episode_log = None
        
        if self.adap_learning_rate == 'success' or self.adap_greediness == 'success' or verbosity >= 1:
            self.episode_log = deque([], maxlen = episode_log_size)
            if use_episode_log_history:
                self.episode_log_history = [0]
                self.episode_log_history_step = 0
            else:
                self.episode_log_history = None
        
        if self.adap_learning_rate == 'fooled' or self.adap_greediness == 'fooled' or self.adap_learning_rate == 'max:fooled,success' or self.adap_greediness == 'max:fooled,success':
            self.fooled_episode_log = deque([], maxlen = episode_log_size)
            
        self.supervisor = supervisor
        if supervisor_share_schedule is None:
            self.supervisor_share_schedule = lambda t: 1
        else:
            self.supervisor_share_schedule = supervisor_share_schedule
        
        self.use_lookahead_tree = use_lookahead_tree
        self.is_looking_ahead = False
        self.lookahead_root = None
        self.lookahead_width = lookahead_width
        self.lookahead_depth = lookahead_depth
        self.lookahead_frequency = lookahead_frequency
        self.lookahead_collapse_threshold = lookahead_collapse_threshold
        
        self.singular_actions = []
        for action in singular_actions:
            if isinstance(action, int):
                self.singular_actions.append(action)
            else:
                self.singular_actions.append(
                    self.environment.get_action_index(action)
                )
        self.singular_action_test_rate = singular_action_test_rate
        if len(self.singular_actions) > 0:
            print(f"Singular actions: {self.singular_actions}")
        
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.device = device
        self.num_cpu_threads = int(num_cpu_threads)
        if self.num_cpu_threads < 1:
            self.num_cpu_threads = 1
        
        self.verbosity = verbosity
        
        if record_action_statistics:
            self.action_counts = np.zeros(self.environment.get_num_action_codes(),)
        else:
            self.action_counts = None
        
        if record_successful_episodes:
            if isinstance(record_successful_episodes, int):
                self.max_successful_episodes_records = record_successful_episodes
            else:
                self.max_successful_episodes_records = -1 # log all
            self.episode_records = []
            self.last_episode_action_strategies = deque([], maxlen = self.episode_max_num_epochs)
        else:
            self.max_successful_episodes_records = 0
        
        self.monitor_success_transitions = monitor_success_transitions
        if monitor_success_transitions:
            self.monitored_success_transitions = []
            
        self.monitor_singular_transitions = monitor_singular_transitions
        if monitor_singular_transitions:
            # initialize singular transition monitor storage
            # structure: for each singular action (cf.
            # self.singular_actions), record the corresponding
            # transitions
            self.monitored_singular_transitions = []
            for action in self.singular_actions:
                self.monitored_singular_transitions.append([])
        
        self.monitor_all_transitions = monitor_all_transitions # NOTE: monitoring replay memory has already been selected above
        self.transition_monitor_frequency = transition_monitor_frequency
        
        self.action_monitors = action_monitors
        self.monitored_actions = []
        for actionIndex, action in enumerate(self.environment.get_actions()):
            for actionMonitor in self.action_monitors:
                if actionMonitor.is_monitored_action(action):
                    self.monitored_actions.append(actionIndex)
                    break
        print(f"monitoring {len(self.monitored_actions)} actions: {self.monitored_actions}")
        
        # internal settings
        self._torch_cudnn_benchmark = True # value of torch.backends.cudnn.benchmark adopted for training
        
        self._launch_new_episode()
        
        
    def _launch_new_episode(self,
                             task = None,
                             lookahead = None):
        """
        Start a new episode, i.e., assign a new task
        and initialize the environment accordingly.

        Parameters
        ----------
        task : object, optional
            the new task or None if a task should be
            assigned by the task generator.
            The default is None.

        Returns
        -------
        None.

        """
        
        if task is None:
            task = self.task_generator.generate_sample()
        
        if lookahead is None:
            lookahead = self.use_lookahead_tree
            
        self.environment.set_task(task)
        try:
            self.state = self.environment.get_state_tensor().to(self.device)
        except IndexError:
            print("Failed to load initial state of environment to device:")
            print(f"{self.environment}")
            raise RuntimeError("Invalid task.")
        
        self.episode_epoch_count = 0
        self.episode_count += 1
        
        if self.max_successful_episodes_records:
            self.last_episode_action_strategies.clear()
            
        if self.verbosity >= 3:
            print(f"Launching episode {self.episode_count}")
            #if self.verbosity >= 3:
            #    print("old environment:")
            #    print(f"{self.environment}")
            print(f"    (trained for {self.training_epoch_count} epochs)")
            print(f"    greediness: {self.greediness_schedule(self.training_epoch_count)}")
            print(f"{self.environment}")
            
        if lookahead and self.training_epoch_count > 0:
            if random.random() < self.lookahead_frequency:
                self.is_looking_ahead = True
                self.is_lookahead_collapsed = False
                # set up lookahead tree
                self.build_lookahead()
                self.analyze_lookahead()
            else:
                self.is_looking_ahead = False
                self.lookahead_root = None
        else:
            self.is_looking_ahead = False
        
    def _step(self, training_mode = True, singular_action_test_index = 0, random_branch_policy = None):
        """
        Perform one step of the agent in the environment
        by selecting an action based on the current state
        and policy.

        Parameters
        ----------
        training_mode : bool, optional
            true if the performed transition should
            be recorded in the replay memory and false
            otherwise. Usually True
            during training and False during production.
            The default is True.

        Raises
        ------
        RuntimeError
            if an illegal action is selected

        Returns
        -------
        None.

        """
        if self.verbosity >= 4:
            print(f"\nepoch {self.episode_epoch_count+1} of episode {self.episode_count} (trained for {self.training_epoch_count} epochs)")
        
        if random_branch_policy is None and training_mode:
            random_branch_policy = True
        
        # select action
        if self.supervisor is None or random.random() >= self.supervisor_share_schedule(self.training_epoch_count):
            #print("on my own") #DEBUG
            while singular_action_test_index < len(self.singular_actions) and random.random() < self.singular_action_test_rate:
                # evaluate next singular action
                action = self.singular_actions[singular_action_test_index]
                if self.environment.get_action(action).can_do(self.environment):
                    if self.verbosity >= 4:
                        print(f"    testing singular action #{singular_action_test_index + 1}")
                    fromEnv = self.environment.clone()[0]
                    break
                else:
                    singular_action_test_index += 1
            else:
                # follow regular action selection
                singular_action_test_index = len(self.singular_actions)
                if self.verbosity >= 4:
                    print("    selecting action regularly")
                action = self.sample_online_action(self.state)       
        else: # supervisor
            #print("consulting supervisor") #DEBUG
            try:
                action = self.supervisor.get_next_action(
                        environment = self.environment,
                        state_tensor = self.state
                    )
                if self.mask_invalid_actions and not self.environment.get_action(action).can_do(self.environment):
                    print(f"Supervisor suggested illegal action {self.environment.get_action(action)} in current environment:")
                    print(f"{self.environment}")
                    raise RuntimeError("Supervisor suggested illegal action.")
                if self.max_successful_episodes_records:
                    self.last_episode_action_strategies.append('supervised')
            except Exception as err:
                print("Supervisor has no clue:")
                print(f"{self.environment}")
                print(f"Error message: {err}")
                action = self.sample_online_action(self.state)
                #raise RuntimeError("Overwhelmed")
            
        if self.verbosity >= 4:
            print(f"    selected action: {self.environment.get_action(action)}")
        
        isMonitoredAction = (self.action_monitors and action in self.monitored_actions)
        if isMonitoredAction:
            # log pre-step environment for use
            # with action monitors
            fromEnv = self.environment.clone()[0]
        
        # carry out action
        if self.is_looking_ahead:
            # action can potentially be retrieved from lookahead
            if self.is_lookahead_collapsed:
                # follow up on collapsed lookahead tree
                #print(f"follow up on collapsed lookahead tree: {action}") #DEBUG
                if action == self.lookahead_root.children[0].action_index:
                    self.lookahead_root = self.lookahead_root.children[0]
                    self.environment = self.lookahead_root.environment
                    status = self.environment.get_reward_status()
                else:
                    raise RuntimeError(f"Expecting to follow up on collapsed lookahead tree, but selected action ({action}) does not match the tree's first child-node action ({self.lookahead_root.children[0].action_index}).")
            else:
                # try to retrieve from lookahead
                # by moving up tree along selected action edge
                # NOTE: besides computational efficiency,
                #     due to possible term shuffling, it is crucial
                #     to extract the environment from the lookahead tree
                #     rather than explicitly carrying out the action
                #     in order to maintain coherence between the
                #     environment and the tree
                #print("move up lookahead tree along selected action edge") #DEBUG
                self.lookahead_root = self.lookahead_root.find_child(action)
                if self.lookahead_root is None:
                    # action had not been previously explored,
                    # carry out action from current environment
                    #print("carry out unexplored action") #DEBUG
                    status = self.environment.step(action)
                    # a new lookahead tree will be built below
                else:
                    # action has been explored,
                    # update environment from tree
                    #print("retrieve result of previously explored action") #DEBUG
                    self.environment = self.lookahead_root.environment
                    status = self.environment.get_reward_status()
        else:
            # normal action (not looking ahead)
            #print(f"carry out action: {action}") #DEBUG
            status = self.environment.step(action)
            
        # check for branch splitting
        numBranches = self.environment.get_num_branches()
        #print(f"resulting branches: {numBranches}") #DEBUG
        if numBranches > 1:
            if random_branch_policy:
                # select and follow random branch
                #print("training: follow random branch") #DEBUG
                status = self.environment.select_branch(random.randrange(0, numBranches))
            else:
                # return to solution manager to split the environment
                # and follow up on all of the individual branches
                #print("test: return to solution manager for branch follow-up") #DEBUG
                return
            
        # retrieve reward
        reward = self.environment.get_reward(status)
        
        if self.verbosity >= 4:
            print(f"    reward: {reward}")
            print(f"{self.environment}")
            #print(f"recording? {record}")
        
        # evaluate step
        isFinished = self.environment.is_finished()
        isBad = self.environment.is_bad()
        #print(f"finished?={isFinished}; bad?={isBad}") #DEBUG
        if isFinished:
            nextState = None
            self.solved_tasks_count += 1
            if self.verbosity >= 3:
                print("task solved:")
                print(f"{self.environment}")
                #input("Press ENTER to continue ...")
        elif isBad:
            nextState = None
            if self.verbosity >= 3:
                print("bad environment:")
                print(f"{self.environment}")
        else:
            try:
                #print("obtain tensor representation of new state") #DEBUG
                nextState = self.environment.get_state_tensor().to(self.device)
            except IndexError:
                # state representation exceeds buffer
                nextState = None
                isBad = True
                reward = self.environment.get_reward('out-of-bounds')
                if self.verbosity >= 3:
                    print(f"Bad state due to lengthy expressions encountered after step {self.episode_epoch_count+1} of episode {self.episode_count}:")
                    print(f"{self.environment}")
            except OverflowError:
                # numerical values too large
                nextState = None
                isBad = True
                reward = self.environment.get_reward('numerical-overflow')
                if self.verbosity >= 3:
                    print(f"Bad state due to numerical overflow encountered after step {self.episode_epoch_count+1} of episode {self.episode_count}:")
                    print(f"{self.environment}")
            except ValueError as err:
                # illegal value (typically internal SymPy error)
                nextState = None
                isBad = True
                reward = self.environment.get_reward('runtime-error')
                if self.verbosity >= 3:
                    print(f"Bad state due to illegal value encountered after step {self.episode_epoch_count+1} of episode {self.episode_count}: {err}")
            except TypeError as err:
                # illegal type (typically internal SymPy error)
                nextState = None
                isBad = True
                reward = self.environment.get_reward('runtime-error')
                if self.verbosity >= 3:
                    print(f"Bad state due to illegal type encountered after step {self.episode_epoch_count+1} of episode {self.episode_count}: {err}")
            except RuntimeError as err:
                nextState = None
                isBad = True
                reward = self.environment.get_reward('runtime-error')
                if self.verbosity >= 1:
                    print(f"Bad state due to runtime error when calculating the state tensor: {err}")
                    print(f"{self.environment}")
        # determined next state tensor
        
        if singular_action_test_index < len(self.singular_actions) and (isBad or reward <= 0):
            # test of singular action failed
            # (bad state or nonpositive reward)
            if self.verbosity >= 4:
                print(f"Singular action test #{singular_action_test_index+1} FAILED.")
                
            # add monitor if requested
            if self.monitor_singular_transitions:
                transitionMonitor = rlenv.monitors.SingularTransitionMonitor(
                        state_tensor = self.state,
                        action_index = action,
                        is_critical = False, # no success, hence presumably not on singular hypersurface
                        reward = reward
                    )
                self.monitored_singular_transitions[singular_action_test_index].append(transitionMonitor)
                
            # reset environment and try next singular or regular action
            self.environment = fromEnv
            self._step(
                training_mode = training_mode,
                singular_action_test_index = singular_action_test_index + 1
            )
            return
        
        # if proceeding until here:
        # outcome was good and/or action selection was regular
        self.episode_epoch_count += 1
        
        if hasattr(self, 'episode_log') and (isFinished or isBad or self.episode_epoch_count >= self.episode_max_num_epochs):
            self.episode_log.append(1 if isFinished else 0)
            print(f"{self.environment.identifier} current success rate: {sum(self.episode_log) / len(self.episode_log)} (learning rate: {self.optimizer.param_groups[0]['lr']}, greediness: {self.greediness_schedule(self.training_epoch_count)})")
            self.episode_log_history_step += 1
            
            if self.episode_log_history and self.episode_log_history_step >= self.episode_log.maxlen:
                self.episode_log_history.append(sum(self.episode_log) / len(self.episode_log))
                self.episode_log_history_step = 0
        
        if training_mode:    
            # store transition to replay memory
            #if self.state is None:
            #    print(f"CAUTION: pushing a None state in from-spot: action={action}, reward={reward}, to={nextState}")
            #    input("Press ENTER to continue ...")
            self.replay_memory.push(self.state, action, nextState, reward)
            self.total_return += reward
            if self.verbosity >= 4:
                print(f"total return: {self.total_return}")
            
            # update training statistics
            if self.action_counts is not None:
                self.action_counts[action] += 1
            
            if self.monitor_success_transitions and reward > 0:
                transitionMonitor = rlenv.monitors.TransitionMonitor(
                        state_tensor = self.state,
                        action_index = action,
                        reward = reward
                    )
                qValues, actionMask = self.evaluate_actions(transitionMonitor.state_tensor)
                transitionMonitor.push_record(
                    self.training_epoch_count,
                    qValues[0, transitionMonitor.action_index].item()
                )
                self.monitored_success_transitions.append(transitionMonitor)
                #input("Press ENTER to continue")
                
            if self.monitor_singular_transitions:
                try:
                    self.monitored_singular_transitions[self.singular_actions.index(action)].append(
                        rlenv.monitors.SingularTransitionMonitor(
                            state_tensor = self.state,
                            action_index = action,
                            is_critical = not isBad,
                            reward = reward
                        )
                    )
                    if self.verbosity >= 4:
                        print("added singular transition monitor")
                        #input("Press ENTER to continue ...")
                except ValueError:
                    # action was not singular [hence the
                    # ValueError raised by .index(action)],
                    # do nothing (do not record transition)
                    pass
                
            if isFinished and self.max_successful_episodes_records and (self.max_successful_episodes_records < 0 or len(self.episode_records) < self.max_successful_episodes_records):
                self.log_current_episode()
        # END if training_mode
        
        if isinstance(self.task_generator, rlenv.platforms.AdversarialTaskGeneratorPlatform):
            # adversarial training: check if episode terminated
            # and adjust reward if so
            if isFinished:
                self.task_generator.adjust_final_sample_reward('adversarial_fail')
            elif isBad or self.episode_epoch_count >= self.episode_max_num_epochs:
                self.task_generator.adjust_final_sample_reward('adversarial_success')
        
        if isMonitoredAction:
            actionObject = self.environment.get_action(action)
            log = {
                    'from_environment': fromEnv,
                    'to_environment': self.environment.copy(),
                    'from_state': self.state,
                    'to_state': nextState,
                    'action_index': action,
                    'action': actionObject,
                    'reward': reward,
                    'status': status,
                    'training_epoch': self.training_epoch_count
                }
            for actionMonitor in self.action_monitors:
                if actionMonitor.is_monitored_action(actionObject):
                    actionMonitor.analyze(**log)
        
        # update state
        self.state = nextState
        
        # update lookahead tree
        if self.is_looking_ahead and not isBad:
            #print("update lookahead tree along selected action edge") #DEBUG
            if self.lookahead_root is None:
                # performed action had not been previously explored
                # set up new lookahead tree from current environment
                #print("set up new lookahead tree") #DEBUG
                self.build_lookahead()
            else:
                # performed action had been performed,
                # detach parent and its other branches
                #print("detach parent and other lookahead branches") #DEBUG
                self.lookahead_root.parent = None
                if not self.is_lookahead_collapsed:
                    # expand leaves to maintain depth
                    #print("continue lookahead exploration") #DEBUG
                    self.lookahead_root.expand_leaves(
                            actions = range(self.environment.get_num_action_codes()),
                            mask_invalid_actions = self.mask_invalid_actions,
                            max_width = self.lookahead_width,
                            num_threads = self.num_cpu_threads
                        )
            self.analyze_lookahead()
        
    def __update_target(self, fraction = 1):
        """
        Overwrite the target network parameters with the current
        online network parameters.
        
        Parameters
        ----------
        fraction : float, optional
            weight for how much the parameters of the target
            should be adjusted in the direction of the online
            network. A value of 1 corresponds to a full
            update, a value of 0 would be no update at all.

        Returns
        -------
        None.

        """
        if fraction < 1:
            # perform soft update
            newTargetStateDict = {}
            onlineStateDict = self.online_network.state_dict()
            targetStateDict = self.target_network.state_dict()
            with torch.no_grad():
                for key, params in onlineStateDict.items():
                    newTargetStateDict[key] = fraction * params + (1.0 - fraction) * targetStateDict[key]
            self.target_network.load_state_dict(newTargetStateDict)
        else:
            # perform full update
            self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.train(False)
        self.target_update_epoch_count = 0
    
    def analyze_action_values_vs_state(self, input_index, test_values):
        trueStateValue = float(self.state[input_index])
        qArray = []
        for value in test_values:
            self.state[input_index] = value
            qValues, _ = self.evaluate_actions(self.state)
            qArray.append(qValues[0].cpu().numpy())
        # restore state
        self.state[input_index] = trueStateValue
        return np.array(qArray)  
        
    def analyze_lookahead(self):
        if self.is_lookahead_collapsed:
            return
        
        # calculate Q values where necessary,
        # restricted to top layer
        #print("calculate required Q values") #DEBUG
        self.lookahead_root.evaluate(
            platform = self,
            force_evaluation = False,
            evaluate_children = False
        )
        #print(f"evaluation complete?={self.lookahead_root.is_evaluated}") #DEBUG
        
        #self.lookahead_root.print(print_environment = False) #DEBUG
        
        # traverse the lookahead tree
        # and check for terminal paths of high learning potential
        #print("check for terminal leaves") #DEBUG
        terminalLeaves = self.lookahead_root.get_terminal_leaves()
        if len(terminalLeaves) > 0:
            if self.verbosity >= 4:
                print(f"Found {len(terminalLeaves)} terminal states in lookahead tree.")
            discountedReturns = []
            initialQValues = []
            
            for node in terminalLeaves:
                if self.verbosity >= 4:
                    print("LEAF STATE:")
                    print(f"{node.environment}")
                discountedReturn = node.reward
                lastChild = None
                depth = 0
                if self.verbosity >= 4:
                    print("REV. ACTION SEQ.:")
                while node.parent is not None:
                    depth += 1
                    lastChild = node
                    node = node.parent
                    #print(f"PARENT AT DEPTH {depth}:")
                    #print(f"{node.environment}")
                    discountedReturn *= self.discount_rate
                    discountedReturn += node.reward
                    
                    if self.verbosity >= 4:
                        print(f"{node.environment.get_action(lastChild.action_index)}")
                discountedReturns.append(discountedReturn)
                initialQValues.append(lastChild.q_value)
                
                if self.verbosity >= 4:
                    print(f"DEPTH: {depth}")
                    print(f"DISC. RET.: {discountedReturn:.2f}")
                    print(f"INIT. QVAL.: {lastChild.q_value}")
                    print("")
            discountedReturns = np.array(discountedReturns)
            initialQValues = np.array(initialQValues)
            try:
                qDiff = np.abs(discountedReturns - initialQValues)
            except Exception as err:
                print(f"Failed to evaluate Q value difference: {err}")
                print("ENVIRONMENT:")
                print(f"{self.environment}")
                print("")
                print(f"# terminal leaves: {len(terminalLeaves)}")
                for node in terminalLeaves:
                    print("LEAF STATE:")
                    print(f"{node.environment}")
                    print("")
                print(f"discounted returns: {discountedReturns}")
                print(f"initial Q values: {initialQValues}")
                return
                    
            maxQDiffIndex = qDiff.argmax()
            if qDiff[maxQDiffIndex] >= self.lookahead_collapse_threshold:
                if self.verbosity >= 4:
                    print(f"Collapse to terminal leaf #{maxQDiffIndex+1}")
                # follow through on the associated path
                node = terminalLeaves[maxQDiffIndex]
                while node is not None:
                    node.kill_siblings()
                    node = node.parent
                self.is_lookahead_collapsed = True
    
    def analyze_monitored_success_transitions(self):
        for transitionMonitor in self.monitored_success_transitions:
            qValues, actionMask = self.evaluate_actions(transitionMonitor.state_tensor)
            transitionMonitor.push_record(
                self.training_epoch_count,
                qValues[0, transitionMonitor.action_index].item()
            )
    
    def build_lookahead(self):
        # TODO: check if environment should be cloned here
        self.lookahead_root = LookaheadNode(
                environment = self.environment
            )
        for depth in range(self.lookahead_depth):
            self.lookahead_root.expand_leaves(
                    actions = range(self.environment.get_num_action_codes()),
                    mask_invalid_actions = self.mask_invalid_actions,
                    max_width = self.lookahead_width,
                    num_threads = self.num_cpu_threads
                )
    
    def evaluate_actions(self, state = None):
        if state is None:
            state = self.state
        else:
            state = state.to(self.device)
            
        with torch.no_grad():
            qValues = self.online_network(state.unsqueeze(0))
        if self.mask_invalid_actions:
            actionMask = self.environment.get_valid_action_mask()
            #print(actionMask)
            actionMask = torch.tensor(actionMask, dtype = torch.bool)
        else:
            actionMask = torch.ones((self.environment.get_num_action_codes(),), dtype = torch.bool)
            
        return qValues, actionMask
    
    def generate_id(self, incl_time = True):
        idStr = "d2qn"
        if self.dtype == torch.float32:
            idStr += "-f32"
        if self.mask_invalid_actions:
            idStr += "-m_ia"
        idStr += f"-M{self.replay_memory.get_capacity()}"
        if self.monitor_all_transitions:
            idStr += f"+mon{self.transition_monitor_frequency}"
            if self.replay_memory.get_monitoring_capacity() != self.replay_memory.get_capacity():
                idStr += f",{self.replay_memory.get_monitoring_capacity()}"
        if hasattr(self.replay_memory, "include_last_transitions") and self.replay_memory.include_last_transitions > 0:
            idStr += "+last"
        if self.use_experience_prioritization:
            idStr += "-XP"
            if self.use_experience_prioritization == "proportional":
                idStr += "+st"
            idStr += f"+_a{self.replay_memory.alpha}+_b{self.replay_memory.beta}"
        if self.steps_per_epoch > 1:
            idStr += f"-p{self.steps_per_epoch}"
        idStr += f"-TUS{self.target_update_skip}"
        if self.target_update_fraction < 1:
            idStr += f"-TUF{self.target_update_fraction}"
        if self.use_double_q_learning:
            idStr += "-2Q"
        idStr += f"-_g{self.discount_rate}"
        if not isinstance(self.loss_function, torch.nn.MSELoss) or self.loss_function.reduction != 'mean':
            idStr += f"-L"
            if isinstance(self.loss_function, torch.nn.MSELoss):
                idStr += "MSE"
            else:
                print(f"WARNING Unknown type of loss function will not be reflected in platform ID.")
            
            if self.loss_function.reduction != 'mean':
                idStr += f"+{self.loss_function.reduction}"
                
        if self.use_wang_loss_extension:
            idStr += "-Wlx"
        idStr += f"-{self.gradient_type}"
        if self.adap_learning_rate:
            idStr += f"-_hA+"
            if self.adap_learning_rate == 'success':
                idStr += 'c'
            elif self.adap_learning_rate == 'fooled':
                idStr += 'f'
            idStr += f"{self.adap_learning_rate_min},{self.adap_learning_rate_max},{self.adap_learning_rate_exp}"
        else:
            idStr += f"-_h{self.learning_rate}"
        idStr += f"-B{self.batch_size}"
        if self.gradient_momentum > 0:
            idStr += f"-_m{self.gradient_momentum}"
        if self.gradient_type == "rmsprop" and self.gradient_denominator_momentum > 0:
            idStr += f"-_a{self.gradient_denominator_momentum}"
        if self.gradient_type == "rmsprop" and self.gradient_denominator_min > 0:
            idStr += f"-_e{self.gradient_denominator_min}"
        if self.gradient_type == "adam":
            idStr += f"-_b{self.gradient_adam_betas[0]},{self.gradient_adam_betas[1]}"
        if self.weight_decay > 0:
            idStr += f"-_l{self.weight_decay}"
        
        #if greediness_schedule_id is not None:
        #    idStr += f"-{greediness_schedule_id}"
        if not self.greedy_action_sampling:
            idStr += "-SAS" # softmax action sampling
        if self.adap_greediness:
            idStr += "-_eA+"
            if self.adap_greediness == 'success':
                idStr += 'c'
            elif self.adap_greediness == 'fooled':
                idStr += 'f'
            idStr += f"{self.adap_greediness_min},{self.adap_greediness_max},{self.adap_greediness_exp}"
        else:
            if isinstance(self.greediness_schedule, Schedule):
                idStr += f"-_e+{self.greediness_schedule}"
        
        if self.supervisor is not None:
            idStr += f"-SV{self.supervisor.name}"
        #    if supervisor_share_schedule_id is not None:
        #        idStr += f",{supervisor_share_schedule_id}"
            if isinstance(self.supervisor_share_schedule, Schedule):
                idStr += f",{self.supervisor_share_schedule}"
        
        if self.use_lookahead_tree:
            idStr += f"-LAT+w{self.lookahead_width}+d{self.lookahead_depth}"
            if self.lookahead_frequency < 1:
                idStr += f"+f{self.lookahead_frequency}"
            if self.lookahead_collapse_threshold > 0:
                idStr += f"+c{self.lookahead_collapse_threshold}"
        
        if self.singular_action_test_rate < 1:
            idStr += f"-SATR{self.singular_action_test_rate}"
        
        if incl_time:
            idStr += f"-t{self.training_epoch_count}"
        
        return idStr
    
    def sample_online_action(self, state):
        """
        Sample an action according to the current policy
        given an environment in the specified state.
        Depending on the current greediness, the action may
        be either be sampled randomly or selected by
        evaluating the online network and choosing the
        highest-valued action. 

        Parameters
        ----------
        state : torch.nn.Tensor
            the state of the environment for which the
            policy should be evaluated

        Returns
        -------
        int
            the index of the selected action

        """
        # debugging: fake-random nongreedy selection
        #if self.training_epoch_count % 2 == 0:
        #    # pseudo-random:
        #    index = self.training_epoch_count // 2
        #    actionMask = np.array(self.environment.get_valid_action_mask(), dtype = np.bool)
        #    availableActions = np.arange(self.environment.get_num_action_codes())[actionMask]
        #    return availableActions[index % len(availableActions)]
        
        # debugging: manual action selection
        #qValues, actionMask = self.evaluate_actions(state)
        #availableActions = np.arange(self.environment.get_num_action_codes())[actionMask.numpy()]
        #for actionIndex in availableActions:
        #    print(f"{actionIndex}: {self.environment.get_action(actionIndex)} {qValues[0, actionIndex].item()}") 
        #return int(input("select next action: "))
        
        #print("sample online action") #DEBUG
        if self.is_looking_ahead and self.is_lookahead_collapsed:
            # follow previously determined path
            # through the lookahead tree
            #print("follow up on collapsed lookahead tree") #DEBUG
            if self.max_successful_episodes_records:
                self.last_episode_action_strategies.append('collapsed-lookahead')
            if self.verbosity >= 4:
                print("    selecting action from collapsed lookahead path")
            return self.lookahead_root.children[0].action_index
        
        # possibly adjust greediness
        if self.adap_greediness == 'success' and len(self.episode_log) > 0:
            if len(self.replay_memory) < self.min_replay_memory_size:
                # filling replay memory without parameter updates,
                # use minimal epsilon
                eps = self.adap_greediness_min
            else:
                eps = self.adap_greediness_min + (self.adap_greediness_max - self.adap_greediness_min) * (1.0 - sum(self.episode_log) / len(self.episode_log)) ** self.adap_greediness_exp
            self.greediness_schedule = lambda t: eps
            
        if random.random() < self.greediness_schedule(self.training_epoch_count):
            # select random action
            #print("select random action") #DEBUG
            if self.max_successful_episodes_records:
                self.last_episode_action_strategies.append('random')
            if self.verbosity >= 4:
                print("    selecting action uniformly at random")
            if self.mask_invalid_actions:
                actionMask = np.array(self.environment.get_valid_action_mask(), dtype = np.bool)
                availableActions = np.arange(self.environment.get_num_action_codes())[actionMask]
                return random.choice(availableActions)
            else:
                return random.randint(0, self.environment.get_num_action_codes() - 1)
        else:
            # select action according to policy
            #print("select greedy action") #DEBUG
            if self.verbosity >= 4:
                if self.greedy_action_sampling:
                    print("    selecting action with highest expected return")
                else:
                    print("    selecting action randomly from softmax distribution over expected return")
                    
            if self.is_looking_ahead:
                # update action values in lookahead tree
                # (top layer) if necessary
                #print("update lookahead top layer") #DEBUG
                self.lookahead_root.evaluate(
                    platform = self,
                    force_evaluation = False,
                    evaluate_children = False
                )
                # extract Q values from lookahead tree
                #print("extract Q values from lookahead root") #DEBUG
                availableActions, availableQValues = self.lookahead_root.get_action_value_data()
            else:
                # calculate Q values
                #print("calculate Q values for current state") #DEBUG
                qValues, actionMask = self.evaluate_actions(state)
                availableQValues = qValues[0, actionMask]
                #print(f"q = {qValues}")
                numActions = self.environment.get_num_action_codes()
                availableActions = np.arange(numActions)[actionMask.numpy()]
            #print(f"available actions: {availableActions}")
            #print(f"torch action mask: {actionMask}")
            #print(f"pre-q: {qValues[0]}")
            #print(f"pos-q: {qValues[0, actionMask]}")
            if self.greedy_action_sampling:
                if self.max_successful_episodes_records:
                    self.last_episode_action_strategies.append('greedy')
                return availableActions[ availableQValues.argmax().item() ]
            else:
                if self.max_successful_episodes_records:
                    self.last_episode_action_strategies.append('softmax-Q')
                actionProbs = torch.nn.functional.softmax(availableQValues, dim = 0)
                #print(f"action probs: {actionProbs}")
                return availableActions[ torch.multinomial(actionProbs, 1).item() ]
            # NOTE: unsqueeze to emulate minibatch of size 1
    
    def load_from_file(file_name,
                       environment,
                       network,
                       task_generator,
                       greediness_schedule = None,
                       use_episode_log_history = True,
                       supervisor = None,
                       supervisor_share_schedule = None,
                       device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                       num_cpu_threads = 1,
                       load_replay_memory = True,
                       layer_map = None,
                       verbosity = 0):
        print(f"Load machine from file '{file_name}'")
        platformDict = torch.load(file_name,
                                  map_location = device)
        # initialize platform with loaded hyperparameters
        platform = D2QPlatform(
                environment = environment,
                network = network,
                task_generator = task_generator,
                loss_function = platformDict['loss_function'],
                use_wang_loss_extension = platformDict['use_wang_loss_extension'] if 'use_wang_loss_extension' in platformDict else False,
                discount_rate = platformDict['discount_rate'],
                replay_memory_size = platformDict['replay_memory_size'],
                min_replay_memory_size = platformDict['min_replay_memory_size'] if 'min_replay_memory_size' in platformDict else platformDict['batch_size'],
                use_experience_prioritization = platformDict['use_experience_prioritization'] if 'use_experience_prioritization' in platformDict else False,
                experience_prioritization_alpha = platformDict['experience_prioritzation_alpha'] if 'experience_prioritization_alpha' in platformDict else 0.5,
                experience_prioritization_beta = platformDict['experience_prioritization_beta'] if 'experience_prioritization_beta' in platformDict else 0.5,
                steps_per_epoch = platformDict['steps_per_epoch'] if 'steps_per_epoch' in platformDict else 1,
                target_update_skip = platformDict['target_update_skip'],
                target_update_fraction = platformDict['target_update_fraction'] if 'target_update_fraction' in platformDict else 1,
                max_num_epochs = platformDict['episode_max_num_epochs'],
                use_double_q_learning = platformDict['use_double_q_learning'] if 'use_double_q_learning' in platformDict else False,
                gradient_type = platformDict['gradient_type'] if 'gradient_type' in platformDict else 'sgd',
                batch_size = platformDict['batch_size'],
                learning_rate = f"adaptive:{platformDict['adap_learning_rate']}" if 'adap_learning_rate' in platformDict and platformDict['adap_learning_rate'] else platformDict['learning_rate'],
                adap_learning_rate_min = platformDict['adap_learning_rate_min'] if 'adap_learning_rate_min' in platformDict else 0.001,
                adap_learning_rate_max = platformDict['adap_learning_rate_max'] if 'adap_learning_rate_max' in platformDict else 0.001,
                adap_learning_rate_exp = platformDict['adap_learning_rate_exp'] if 'adap_learning_rate_exp' in platformDict else 1.0,
                gradient_momentum = platformDict['gradient_momentum'] if 'gradient_momentum' in platformDict else 0,
                gradient_denominator_momentum = platformDict['gradient_denominator_momentum'] if 'gradient_denominator_momentum' in platformDict else 0.99,
                gradient_denominator_min = platformDict['gradient_denominator_min'] if 'gradient_denominator_min' in platformDict else 1.0e-8,
                gradient_adam_betas = platformDict['gradient_adam_betas'] if 'gradient_adam_betas' in platformDict else (0.9, 0.999),
                weight_decay = platformDict['weight_decay'] if 'weight_decay' in platformDict else 0,
                greedy_action_sampling = platformDict['greedy_action_sampling'] if 'greedy_action_sampling' in platformDict else True,
                greediness_schedule = greediness_schedule,
                adap_greediness_min = platformDict.get('adap_greediness_min', 0),
                adap_greediness_max = platformDict.get('adap_greediness_max', 1),
                adap_greediness_exp = platformDict.get('adap_greediness_exp', 1),
                use_episode_log_history = use_episode_log_history,
                supervisor = supervisor,
                supervisor_share_schedule = supervisor_share_schedule,
                mask_invalid_actions = platformDict['mask_invalid_actions'] if 'mask_invalid_actions' in platformDict else False,
                use_lookahead_tree = platformDict['use_lookahead_tree'] if 'use_lookahead_tree' in platformDict else False,
                lookahead_frequency = platformDict['lookahead_frequency'] if 'lookahead_frequency' in platformDict else 1,
                lookahead_collapse_threshold = platformDict['lookahead_collapse_threshold'] if 'lookahead_collapse_threshold' in platformDict else 0,
                lookahead_width = platformDict['lookahead_width'] if 'lookahead_width' in platformDict else 0,
                lookahead_depth = platformDict['lookahead_depth'] if 'lookahead_depth' in platformDict else 1,
                singular_actions = platformDict['singular_actions'] if 'singular_actions' in platformDict else [],
                singular_action_test_rate = platformDict['singular_action_test_rate'] if 'singular_action_test_rate' in platformDict else 1.0,
                device = device,
                num_cpu_threads = num_cpu_threads,
                record_successful_episodes = platformDict['max_successful_episodes_records'] if 'max_successful_episodes_records' in platformDict else 0,
                monitor_success_transitions = platformDict.get('monitor_success_transitions', False),
                monitor_singular_transitions = platformDict.get('monitor_singular_transitions', False),
                monitor_all_transitions = platformDict.get('monitor_all_transitions', False),
                transition_monitor_frequency = platformDict.get('transition_monitor_frequency', 1),
                verbosity = verbosity
            )
        # load state
        platform.online_network.load_state_dict(rlenv.networks.D2QNetwork.transform_state_dict(platformDict['online_network.state_dict'], layer_map = layer_map))
        platform.target_network.load_state_dict(rlenv.networks.D2QNetwork.transform_state_dict(platformDict['target_network.state_dict'], layer_map = layer_map))
        platform.optimizer.load_state_dict(platformDict['optimizer.state_dict'])
        platform.training_epoch_count = platformDict['training_epoch_count']
        platform.training_acc_loss = platformDict['training_acc_loss']
        platform.total_return = platformDict['total_return']
        platform.solved_tasks_count = platformDict['solved_tasks_count']
        platform.episode_count = platformDict['episode_count']
        platform.target_update_epoch_count = platformDict['target_update_epoch_count'] if 'target_update_epoch_count' in platformDict else platform.target_update_skip
        
        if 'episode_log' in platformDict:
            platform.episode_log = platformDict['episode_log']
        
        if use_episode_log_history and 'episode_log_history' in platformDict and platformDict['episode_log_history']:
            platform.episode_log_history = platformDict['episode_log_history']
        
        if 'fooled_episode_log' in platformDict:
            platform.fooled_episode_log = platformDict['fooled_episode_log']
        
        if load_replay_memory:
            if 'replay_memory' in platformDict:
                platform.replay_memory = platformDict['replay_memory']
            else:
                platform.replay_memory = torch.load(file_name + ".mem",
                                                    map_location = device)
                
        if platform.monitor_success_transitions:
            platform.monitored_success_transitions = torch.load(file_name + ".success.mon", map_location = device)
        
        if platform.monitor_singular_transitions:
            platform.monitored_singular_transitions = torch.load(file_name + ".singular.mon", map_location = device)
        
        # statistics
        if 'action_counts' in platformDict:
            platform.action_counts = platformDict['action_counts']
        else:
            platform.action_counts = None
            
        if platform.max_successful_episodes_records:
            platform.episode_records = platformDict['episode_records']
        
        #platform.__update_target()
        platform._launch_new_episode()
        
        return platform
    
    def log_current_episode(self):
        logEntry = {
                'task': self.environment.get_task(),
                'episode_count': self.episode_count,
                'training_epoch_count': self.training_epoch_count,
                'greediness': self.greediness_schedule(self.training_epoch_count),
                'actions': self.replay_memory.get_last_actions(self.episode_epoch_count),
                'action_strategies': list(self.last_episode_action_strategies)
            }
        self.episode_records.append(logEntry)
        
        if self.verbosity >= 2:
            print(f"Log entry #{len(self.episode_records)}: episode {self.episode_count} of {self.episode_epoch_count} epochs")
            print(f"    for task {logEntry['task']}")
            print(f"    after {self.training_epoch_count} training epochs")
            numRandomActions = sum([s == 'random' for s in self.last_episode_action_strategies])
            print(f"    random share: {100 * numRandomActions / len(self.last_episode_action_strategies):.1f} %")
            numSupervisedActions = sum([s == 'supervised' for s in self.last_episode_action_strategies])
            print(f"    supervised share: {100 * numSupervisedActions / len(self.last_episode_action_strategies):.1f} %")
            if self.use_lookahead_tree:
                numCollapsedLookaheadActions = sum([s == 'collapsed-lookahead' for s in self.last_episode_action_strategies])
                print(f"    lookahead share: {100 * numCollapsedLookaheadActions / len(self.last_episode_action_strategies):.1f} %")
            #input("Press ENTER to continue ...")
            
    def print_action_values(self, state = None, limit = None):
        if state is None:
            state = self.state
        if limit is None:
            limit = self.environment.get_num_action_codes()
        
        # evaluate all actions
        qValues, actionMask = self.evaluate_actions(state)
        qValues = qValues[0]
        ranking = qValues.argsort(descending = True)
        actionProbs = torch.nn.functional.softmax(qValues[actionMask], dim = 0).sort(descending = True).values
        #print(f"qvalues: {qValues}")
        #print(f"action mask: {actionMask}")
        #print(f"valid qvalues: {qValues[actionMask]}")
        #print(f"ranking: {ranking}")
        #print(f"action probs: {actionProbs}")
        validRank = 0
        for rank in range(limit):
            action = self.environment.get_action(ranking[rank])
            if actionMask[ranking[rank]]:
                print("\x1b[0m\x1b[1m", end = '')
                print(f"{rank+1:2}. {qValues[ranking[rank]]:.2f} | {100*actionProbs[validRank].item():>5.1f} % {action} (#{ranking[rank]})")
                validRank += 1
            else:
                print("\x1b[0m\x1b[31m", end = '')
                print(f"{rank+1:2}. {qValues[ranking[rank]]:.2f}           {action} (#{ranking[rank]})")
            
        print("\x1b[0m", end = '')
    
    def save_online_network_to_file(self, file_name):
        torch.save(self.online_network, file_name)
    
    def save_to_file(self, file_name, save_replay_memory = True):
        platformDict = {
                # global properties
                'dtype': self.dtype,
                'replay_memory_size': self.replay_memory.get_capacity(),
                'min_replay_memory_size': self.min_replay_memory_size,
                'use_experience_prioritization': self.use_experience_prioritization,
                'steps_per_epoch': self.steps_per_epoch,
                'target_update_skip': self.target_update_skip,
                'target_update_fraction': self.target_update_fraction,
                'use_double_q_learning': self.use_double_q_learning,
                'discount_rate': self.discount_rate,
                'episode_max_num_epochs': self.episode_max_num_epochs,
                'gradient_type': self.gradient_type,
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate,
                'gradient_momentum': self.gradient_momentum,
                'loss_function': self.loss_function,
                'use_wang_loss_extension': self.use_wang_loss_extension,
                'mask_invalid_actions': self.mask_invalid_actions,
                'greedy_action_sampling': self.greedy_action_sampling,
                'use_lookahead_tree': self.use_lookahead_tree,
                'monitor_success_transitions': self.monitor_success_transitions,
                'monitor_all_transitions': self.monitor_all_transitions,
                # current state
                'online_network.state_dict': self.online_network.state_dict(),
                'target_network.state_dict': self.target_network.state_dict(),
                'optimizer.state_dict': self.optimizer.state_dict(),
                #'replay_memory': self.replay_memory,
                'training_epoch_count': self.training_epoch_count,
                'training_acc_loss': self.training_acc_loss,
                'total_return': self.total_return,
                'solved_tasks_count': self.solved_tasks_count,
                'episode_count': self.episode_count,
                'target_update_epoch_count': self.target_update_epoch_count,
                'max_successful_episodes_records': self.max_successful_episodes_records,
                'singular_actions': self.singular_actions,
                'singular_action_test_rate': self.singular_action_test_rate,
                'transition_monitor_frequency': self.transition_monitor_frequency
            }
        
        if self.adap_learning_rate:
            platformDict['adap_learning_rate'] = self.adap_learning_rate
            platformDict['adap_learning_rate_min'] = self.adap_learning_rate_min
            platformDict['adap_learning_rate_max'] = self.adap_learning_rate_max
            platformDict['adap_learning_rate_exp'] = self.adap_learning_rate_exp
            if self.adap_learning_rate == 'success' or self.adap_learning_rate == "max:fooled,success":
                platformDict['episode_log'] = self.episode_log
            if self.adap_learning_rate == 'fooled' or self.adap_learning_rate == "max:fooled,success":
                platformDict['fooled_episode_log'] = self.fooled_episode_log
        
        if self.adap_greediness:
            platformDict['adap_greediness'] = self.adap_greediness
            platformDict['adap_greediness_min'] = self.adap_greediness_min
            platformDict['adap_greediness_max'] = self.adap_greediness_max
            platformDict['adap_greediness_exp'] = self.adap_greediness_exp
            if self.adap_greediness== 'success' or self.adap_greediness == 'max:fooled,success':
                platformDict['episode_log'] = self.episode_log
            if self.adap_greediness == 'fooled' or self.adap_greediness == 'max:fooled,success':
                platformDict['fooled_episode_log'] = self.fooled_episode_log
            
        if self.episode_log_history:
            platformDict['episode_log_history'] = self.episode_log_history
        
        if self.use_lookahead_tree:
            platformDict['lookahead_width'] = self.lookahead_width
            platformDict['lookahead_depth'] = self.lookahead_depth
            platformDict['lookahead_frequency'] = self.lookahead_frequency
            platformDict['lookahead_collapse_threshold'] = self.lookahead_collapse_threshold
            
        if self.gradient_type == 'rmsprop':
            platformDict['gradient_denominator_momentum'] = self.gradient_denominator_momentum
            platformDict['gradient_denominator_min'] = self.gradient_denominator_min
        
        if self.gradient_type == 'adam':
            platformDict['gradient_adam_betas'] = self.gradient_adam_betas
        
        if self.action_counts is not None:
            platformDict['action_counts'] = self.action_counts
            
        if self.max_successful_episodes_records:
            platformDict['episode_records'] = self.episode_records
            
        if self.monitor_success_transitions:
            # store transition monitors in separate file
            torch.save(self.monitored_success_transitions, file_name + ".success.mon")
            
        if self.monitor_singular_transitions:
            # store transition monitors in separate file
            torch.save(self.monitored_singular_transitions, file_name + ".singular.mon")
        
        torch.save(platformDict, file_name)
        
        if save_replay_memory:
            # store replay memory in separate file
            torch.save(self.replay_memory, file_name + ".mem")
            
        
    
    def solve_task(self,
                   task = None,
                   step_by_step = False,
                   step_evaluator = None,
                   branch_code = '*'):
        """
        Solve a task in production mode,
        i.e., without recording the transitions to the
        replay memory and without updating network parameters.

        Parameters
        ----------
        task : object
            the task to be solved
        step_by_step : bool, optional
            whether or not to pause after each step
            and wait for the user to press enter to proceed.
            The default is False.

        Returns
        -------
        dict
            a dictionary of the solutions found for the problem:
            the key of each entry indicates the solution branch,
            the value is a 3-tuple:
                (is_finished, final_state, assumptions),
            consisting of
                * a boolean indicating whether or not the entry
            is a genuine solution,
                * the final state of the environment representing
                  the solution,
                * a list of assumptions that may restrict the
                  solutions validity
        """
        if task is not None:
            # new task specified, start episode
            self._launch_new_episode(task,
                                      lookahead = False)
            # (otherwise, continue with current task)
        
        if step_evaluator is not None:
            step_evaluator.next_task(self.environment)
        
        while not self.environment.is_finished():
            if step_by_step:
                if self.verbosity <= 2:
                    print(f"state: {self.environment.get_state()}")
                self.supervisor = None
                instr = input("\nPress ENTER to continue")
                while instr != "":
                    args = instr.split(' ')
                    cmd = args[0]
                    if instr == "quit" or instr == "q":
                        break
                    elif cmd == "list_actions" or cmd == "la":
                        print("ACTION TABLE:")
                        for actionIndex, action in enumerate(self.environment.get_actions()):
                            print(f"    [{actionIndex:3}] {action}")
                    elif cmd == "rank_actions" or instr == "ra":
                        print("ACTION RANKING:")
                        self.print_action_values()
                    elif cmd == "print_state" or cmd == "ps":
                        print("STATE:")
                        print(str(self.state))
                    elif cmd == "set_state"or cmd == "ss":
                        indices = tuple(list_from_str(args[1], type = int, sep = ','))
                        self.state[indices] = float(args[-1])
                    elif cmd == "plot_state_dependence" or cmd == "psd":
                        inputIndices = tuple(list_from_str(args[1], type = int, sep = ','))
                        
                        if len(args) < 2 or args[2] == '*':
                            outputIndices = tuple(range(self.environment.get_num_action_codes()))
                        else:
                            outputIndices = tuple(list_from_str(args[2], type = int, sep = ','))
                        if len(args) > 3:
                            plotRange = list_from_str(args[3], type = float, sep = ':')
                            if len(plotRange) < 3:
                                plotRange.append((plotRange[1] - plotRange[0]) / 100)
                        else:
                            plotRange = [-self.environment.number_absmax, self.environment.number_absmax, 2*self.environment.number_absmax / 100]
                        
                        values = np.arange(*plotRange)
                        qArray = self.analyze_action_values_vs_state(inputIndices, values)
                        
                        for actionIndex in outputIndices:
                            plt.plot(values, qArray[:, actionIndex])
                        plt.show()
                    else:
                        # enforce specific action
                        self.supervisor = rlenv.supervised.DumbSupervisor(int(instr))
                        break
                    instr = input("\nPress ENTER to continue")
                if instr == "quit" or instr == "q":
                    break
            # END if step_by_step
            
            # carry out next transformation step
            self._step(training_mode = False)
            
            if self.environment.is_bad() or self.episode_epoch_count >= self.episode_max_num_epochs:
                break
            
            # check for branching
            numBranches = self.environment.get_num_branches()
            if numBranches > 1:
                if self.verbosity >= 2:
                    print(f"    Splitting branch '{branch_code}' into {numBranches} sub-branches.")
                # clone environment
                branchedEnvironments = self.environment.clone(numBranches)
                branchedSolutions = {}
                # pick one branch in each of the clones
                # and follow the solution
                for branchIndex, branchedEnv in enumerate(branchedEnvironments):
                    if self.verbosity >= 2:
                        print(f"    Following branch '{branch_code}_{branchIndex}.")
                    self.environment = branchedEnv
                    self.environment.select_branch(branchIndex)
                    
                    try:
                        self.state = self.environment.get_state_tensor().to(self.device)
                    except:
                        if self.verbosity >= 1:
                            print(f"Invalid state tensor in branch '{branch_code}':")
                            print(f"{self.environment}")
                        continue
                    
                    if step_evaluator is not None:
                        step_evaluator.evaluate(self.environment)
                    
                    # add solutions from current branch to collection
                    branchedSolutions.update(
                        self.solve_task(
                            task = None,
                            step_by_step = step_by_step,
                            step_evaluator = step_evaluator,
                            branch_code = f"{branch_code}_{branchIndex}")
                    )
                # return collected solutions from all branches
                return branchedSolutions
            else: # only one branch
                if step_evaluator is not None:
                    step_evaluator.evaluate(self.environment)
            # END check for branching
        # END while not self.environment.is_finished()
        
        # end of solution attempt
        if self.verbosity >= 2:
            if self.environment.is_finished():
                print(f"    Solved task: {self.environment.get_state()}")
            else:
                print(f"    Failed to solve task in {self.episode_epoch_count} steps.")
                
        if step_evaluator is not None:
            if self.environment.is_finished():
                # all good
                pass
            elif self.environment.is_bad():
                step_evaluator.abort("bad")
            else:
                step_evaluator.abort("timeout")
        
        return {branch_code: (self.environment.is_finished(), self.environment.get_state(), self.environment.get_assumptions())}
    
    def test(self,
             num_tasks,
             task_evaluator = None, # evaluator function
             step_evaluator = None, # step evaluation function
             task_generator = None):
        if task_generator is None:
            task_generator = self.task_generator
            
        for k in range(num_tasks):
            task = task_generator.generate_sample()
            if self.verbosity >= 2:
                print(f"Test task {k+1}: {task}")
            self.solve_task(task = task,
                            step_evaluator = step_evaluator)
             
            # NOTE: in case of multiple solutions
            #    (branching of environment), only the last
            #    branch is evaluated
            if task_evaluator is not None:
                task_evaluator.evaluate(self.environment,
                                        step_evaluator = step_evaluator)
    
    def train(self,
              num_epochs,
              generate_new_samples = True):
        """
        Train the online network for the specified number
        of epochs.

        Parameters
        ----------
        num_epochs : int
            number of epochs to train for
        generate_new_samples : bool, optional
            whether or not new transitions should be
            generated during training and stored in the replay
            memory.
            The default is True.

        Returns
        -------
        int
            a status code indicating whether training
            proceeded successfully or had to be aborted
            due to a runtime error

        """
        if self.verbosity >= 2:
            print("Starting new training period")
            print(f"    of {num_epochs} epochs")
            print(f"    from t = {self.training_epoch_count}")
        
        torch.backends.cudnn.benchmark = self._torch_cudnn_benchmark
        
        for epoch in range(num_epochs):
            if generate_new_samples:
                for k in range(self.steps_per_epoch):
                    # check if there is an active episode,
                    # otherwise launch new one
                    if self.environment.is_finished() or self.environment.is_bad() or self.episode_epoch_count >= self.episode_max_num_epochs:
                        self._launch_new_episode()
                    
                    # perform step in current environment
                    # to fill replay memory
                    self._step(training_mode = True)
              
            if len(self.replay_memory) < self.min_replay_memory_size:
                # skip parameter updates
                continue
            
            # sample minibatch from replay memory
            replaySamples = self.replay_memory.generate_sample(self.batch_size)
            #print(f"samples: {replaySamples}")
            
            # transpose batch: store lists of attribute values
            # for each sample
            # in new replay transition (as attributes),
            # cf. https://stackoverflow.com/questions/19339/transpose-unzip-function-inverse-of-zip/19343#19343
            if self.use_experience_prioritization:
                batch = PrioritizedReplayTransition(*zip(*replaySamples))
                #batchPriorities = batch.priority
                #print(f"batch priorities: {batch.priority}")
            else:
                batch = ReplayTransition(*zip(*replaySamples))
            
            # erase gradients
            self.optimizer.zero_grad(set_to_none = True)
            
            # calculate predicted values of the online
            # network for the selected actions in the batch
            #print(f"first state: {batch.from_state[0]}")
            batchFromStates = torch.stack(batch.from_state).to(self.device)
            #print(f"batch from_state: {batchFromStates.shape}")
            batchActions = torch.tensor(batch.action, device = self.device)
            #print(f"batch action: {batchActions.shape}")
            qPred = self.online_network(batchFromStates)
            #print(f"qPred.shape: {qPred.shape}")
            qPred = qPred.gather(1, batchActions.unsqueeze(1)).squeeze(1)
            
            # determine indices of non-terminal target states
            toStates = batch.to_state
            nonTerminalSampleMask = [state is not None for state in toStates]
            
            nonTerminalToStates = torch.stack(list(itertools.compress(toStates, nonTerminalSampleMask))).to(self.device)
            # calculate values of final states according
            # to target network;
            # with double Q learning: evaluate at actions
            # selected by online network
            qTarget = torch.zeros(self.batch_size, dtype = self.dtype, device = self.device)
            if self.use_double_q_learning:
                # cf. van Hasselt, Guez, Silver (2016)
                nonTerminalQTargetOnline, nonTerminalQTargetOnlineIndices = self.online_network(nonTerminalToStates).max(dim = 1)
                qTarget[nonTerminalSampleMask] = self.target_network(nonTerminalToStates)[range(len(nonTerminalQTargetOnlineIndices)), nonTerminalQTargetOnlineIndices]
            else:
                qTarget[nonTerminalSampleMask] = self.target_network(nonTerminalToStates).max(dim = 1).values.detach()
            qTarget *= self.discount_rate
            
            batchReward = torch.tensor(batch.reward, dtype = self.dtype, device = self.device)
            qTarget += batchReward
            
            #print(f"qPred = {qPred} (absmax = {qPred.abs().max()})")
            #print(f"qTarget = {qTarget} (absmax = {qTarget.abs().max()})")
            loss = self.loss_function(qPred, qTarget)
            #print(f"loss (pre-extension) = {loss}")
            
            if self.use_wang_loss_extension:
                # cf. Wang, Ueda (2021) PREP
                # calculate online loss
                qTargetOnline = torch.zeros(self.batch_size, dtype = self.dtype, device = self.device, requires_grad = True)
                if not self.use_double_q_learning:
                    # with double Q learning, the target
                    # network has already been evaluated
                    # above
                    nonTerminalQTargetOnline = self.online_network(nonTerminalToStates).max(dim = 1).values
                #qTargetOnline[nonTerminalSampleMask] = nonTerminalQTargetOnline
                qTargetOnline = qTargetOnline.masked_scatter(torch.tensor(nonTerminalSampleMask, dtype = torch.bool, device = self.device), nonTerminalQTargetOnline)
                qTargetOnline *= self.discount_rate
                qTargetOnline += batchReward
                
                onlineLoss = self.loss_function(qPred, qTargetOnline)
                
                loss = torch.where(onlineLoss > loss, onlineLoss, loss)
                #if onlineLoss > loss:
                #    #print("using online loss")
                #    loss = onlineLoss
            
            if self.use_experience_prioritization:
                # perform importance-sampling reweighting
                loss *= self.replay_memory.get_weights()
                # update batch priorities
                self.replay_memory.update_priorities(replaySamples, torch.sqrt(loss.detach()))
            
            if loss.dim() > 0:
                loss = loss.mean()
            
            # calculate gradients and update parameters
            loss.backward()
            self.optimizer.step()
            
            # possibly adjust learning rate
            if self.adap_learning_rate == 'success':
                lr = self.adap_learning_rate_min + (self.adap_learning_rate_max - self.adap_learning_rate_min) * (1.0 - sum(self.episode_log) / len(self.episode_log)) ** self.adap_learning_rate_exp
                for optGroup in self.optimizer.param_groups:
                    optGroup['lr'] = lr
            
            
            # check for update for target network
            self.target_update_epoch_count += 1
            if self.target_update_epoch_count >= self.target_update_skip:
                self.__update_target(fraction = self.target_update_fraction)
            
            # re-evaluate Q values in lookahead tree
            # to account for changes of network weights
            if self.use_lookahead_tree and self.is_looking_ahead and self.lookahead_root is not None:
            #    self.lookahead_root.evaluate(
            #            platform = self,
            #            force_evaluation = True
            #        )
            # NOTE: direct evaluation no longer needed;
            #     evaluation is restricted
            #     to the root node (first layer) and carried out
            #     when sampling an action or analyzing the tree;
            #     instead, enforce re-evaluation of root node here
            #     when required
                self.lookahead_root.is_evaluated = False
            
            
            self.training_epoch_count += 1
            self.training_acc_loss += loss.item()
            
            # check and update monitored transitions
            if self.training_epoch_count % self.transition_monitor_frequency == 0:
                if self.monitor_success_transitions:
                    self.analyze_monitored_success_transitions()
                if self.monitor_all_transitions:
                    self.replay_memory.record(self)
            if self.verbosity >= 3 and self.training_epoch_count % 100 == 0:
                print(f"    epoch {self.training_epoch_count}: loss = {loss.item()}")
                
            if math.isnan(loss):
                if self.verbosity >= 1:
                    print(f"qPred = {qPred} (absmax = {qPred.abs().max()})")
                    print(f"qTarget = {qTarget} (absmax = {qTarget.abs().max()})")
                    print(f"Loss evaluated to NAN in training epoch t = {self.training_epoch_count}. Aborting training.")
                return EVAL_NAN
        # end of training loop
        return EVAL_SUCCESS
                
# END class D2QPlatform

class AdversarialTaskGeneratorPlatform(D2QPlatform, rlenv.tasks.TaskGenerator):
    def __init__(self,
                 environment,
                 network,
                 task_generator,
                 loss_function,
                 discount_rate = 0.95,
                 replay_memory_size = 10000,
                 min_replay_memory_size = None,
                 steps_per_epoch = 1,
                 target_update_skip = 10,
                 target_update_fraction = 1,
                 use_double_q_learning = False,
                 max_num_epochs = 100,
                 batch_size = 1000,
                 gradient_type = 'sgd',
                 learning_rate = 0.001,
                 adap_learning_rate_min = 0.001,
                 adap_learning_rate_max = 0.001,
                 adap_learning_rate_exp = 1.0,
                 episode_log_size = 100,
                 greedy_action_sampling = True,
                 greediness_schedule = None,
                 adap_greediness_min = 0,
                 adap_greediness_max = 1,
                 adap_greediness_exp = 1,
                 mask_invalid_actions = False,
                 device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 num_cpu_threads = 1,
                 record_action_statistics = True,
                 verbosity = 0):
        rlenv.platforms.D2QPlatform.__init__(
                self,
                environment = environment,
                network = network,
                task_generator = task_generator,
                loss_function = loss_function,
                discount_rate = discount_rate,
                replay_memory_size = replay_memory_size,
                min_replay_memory_size = min_replay_memory_size,
                steps_per_epoch = steps_per_epoch,
                target_update_skip = target_update_skip,
                target_update_fraction = target_update_fraction,
                use_double_q_learning = use_double_q_learning,
                max_num_epochs = max_num_epochs,
                batch_size = batch_size,
                gradient_type = gradient_type,
                learning_rate = learning_rate,
                adap_learning_rate_min = adap_learning_rate_min,
                adap_learning_rate_max = adap_learning_rate_max,
                adap_learning_rate_exp = adap_learning_rate_exp,
                episode_log_size = episode_log_size,
                greedy_action_sampling = greedy_action_sampling,
                greediness_schedule = greediness_schedule,
                adap_greediness_min = adap_greediness_min,
                adap_greediness_max = adap_greediness_max,
                adap_greediness_exp = adap_greediness_exp,
                mask_invalid_actions = mask_invalid_actions,
                device = device,
                num_cpu_threads = num_cpu_threads,
                record_action_statistics = record_action_statistics,
                verbosity = verbosity
            )
        rlenv.tasks.TaskGenerator.__init__(self)
        
        self.steps_since_training_update = 0
        
    def from_platform(platform):
        #atgp = AdversarialTaskGeneratorPlatform(
        #        environment = platform.environment,
        #        network = platform.online_network,
        #        task_generator = platform.task_generator,
        #        loss_function = platform.loss_function
        #    )
        # adopt all attributes
        #for key, value in platform.__dict__.items():
        #    atgp.__dict__[key] = value
            
        #return atgp
        platform.__class__ = AdversarialTaskGeneratorPlatform
        rlenv.tasks.TaskGenerator.__init__(platform)
        platform.steps_since_training_update = 0
        return platform
    
    def load_from_file(file_name,
                       environment,
                       network,
                       task_generator,
                       greediness_schedule = None,
                       use_episode_log_history = True,
                       supervisor = None,
                       supervisor_share_schedule = None,
                       device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                       num_cpu_threads = 1,
                       load_replay_memory = True,
                       layer_map = None,
                       verbosity = 0):
        return AdversarialTaskGeneratorPlatform.from_platform(
                D2QPlatform.load_from_file(
                        file_name = file_name,
                        environment = environment,
                        network = network,
                        task_generator = task_generator,
                        greediness_schedule = greediness_schedule,
                        use_episode_log_history = use_episode_log_history,
                        supervisor = supervisor,
                        supervisor_share_schedule = supervisor_share_schedule,
                        device = device,
                        num_cpu_threads = num_cpu_threads,
                        load_replay_memory = load_replay_memory,
                        layer_map = layer_map,
                        verbosity = verbosity
                    )
            )     
    
    def generate_sample(self, training_mode = True):
        # launch new episode
        self._launch_new_episode()
        
        # let the agent transform the equation
        # until it submits it
        while not self.environment.is_finished():
            if self.environment.is_bad():
                # an error occurred
                if self.verbosity >= 4:
                    print("Error when trying to generate new task:")
                    print(f"{self.environment}")
                self._launch_new_episode()
            elif self.episode_epoch_count >= self.episode_max_num_epochs:
                # exceed maximum number of admissible steps
                if self.verbosity >= 4:
                    print("Too many steps to generate new task. Start from scratch.")
                self._launch_new_episode()
            else:
                self._step(training_mode = training_mode, random_branch_policy = True)
                
                if training_mode:
                    self.steps_since_training_update += 1
                    if self.steps_since_training_update >= self.steps_per_epoch:
                        status = self.train(
                                num_epochs = 1,
                                generate_new_samples = False
                            )
                        self.steps_since_training_update = 0
                        if status != EVAL_SUCCESS:
                            raise RuntimeError(f"ERROR during training of the task generator (code {status})")
        
        # extract sample equation from environment
        eqn = self.environment.get_state()
        if self.verbosity >= 1:
            print(f"{self.environment.identifier} adversarial sample #{self.episode_count}: {eqn}")
        return eqn
    
    def adjust_final_sample_reward(self, status):
        # update the reward of the final transition
        # which led to the generated sample
        newReward = self.environment.get_reward(status)
        if self.verbosity >= 1:
            print(f"{self.environment.identifier} adjusting reward of final transition: {newReward} (status: {status})")
        transition = self.replay_memory[-1]
        self.replay_memory[-1] = ReplayTransition(
                from_state = transition.from_state,
                action = transition.action,
                to_state = transition.to_state,
                reward = newReward
            )
        
        if hasattr(self, 'fooled_episode_log'):
            self.fooled_episode_log.append(1 if status == "adversarial_success" else 0)
            foolingRate = sum(self.fooled_episode_log) / len(self.fooled_episode_log)
            print(f"{self.environment.identifier} current fooling rate: {foolingRate}")
            
            if self.adap_learning_rate == "fooled":
                lr = self.adap_learning_rate_min + (self.adap_learning_rate_max - self.adap_learning_rate_min) * (1.0 - foolingRate) ** self.adap_learning_rate_exp
                for optGroup in self.optimizer.param_groups:
                    optGroup['lr'] = lr
            elif self.adap_learning_rate == "max:fooled,success":
                successRate = sum(self.episode_log) / len(self.episode_log)
                rate = min(foolingRate, successRate)
                lr = self.adap_learning_rate_min + (self.adap_learning_rate_max - self.adap_learning_rate_min) * (1.0 - rate) ** self.adap_learning_rate_exp
                #print(f"set LR={lr}, rate={rate}, min={self.adap_learning_rate_min}, max={self.adap_learning_rate_max}, exp={self.adap_learning_rate_exp}")
                for optGroup in self.optimizer.param_groups:
                    optGroup['lr'] = lr
                        
            if self.adap_greediness == 'fooled':
                eps = self.adap_greediness_min + (self.adap_greediness_max - self.adap_greediness_min) * (1.0 - foolingRate) ** self.adap_greediness_exp
                self.greediness_schedule = lambda t: eps
            elif self.adap_greediness == 'max:fooled,success':
                successRate = sum(self.episode_log) / len(self.episode_log)
                rate = min(foolingRate, successRate)
                eps = self.adap_greediness_min + (self.adap_greediness_max - self.adap_greediness_min) * (1.0 - rate) ** self.adap_greediness_exp
                #print(f"set EPS={eps}, rate={rate}, min={self.adap_greediness_min}, max={self.adap_greediness_max}, exp={self.adap_greediness_exp}")
                self.greediness_schedule = lambda t: eps

    
