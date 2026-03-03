import gymnasium as gym
import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import random
import torch
from torch import nn
import yaml

from replay import ReplayMemory
from model import DQN

from datetime import datetime, timedelta
import argparse
import itertools

## flappy bird gymnasium
import os

RES_DIR = "results"

matplotlib.use('Agg')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
device = 'cpu' 


class DQNAgent:

    def __init__(self):
        with open("hyperparameters.yaml", 'r') as f:
            raw = yaml.safe_load(f)

        self.config = raw['flappybird1']

        self.env_id             = self.config['env_id']
        self.learning_rate_a    = self.config['learning_rate_a']        # learning rate (alpha)
        self.discount_factor_g  = self.config['discount_factor_g']      # discount rate (gamma)
        self.network_sync_rate  = self.config['network_sync_rate']      # number of steps the agent takes before syncing the policy and target network
        self.replay_memory_size = self.config['replay_memory_size']     # size of replay memory
        self.mini_batch_size    = self.config['mini_batch_size']        # size of the training data set sampled from the replay memory
        self.epsilon_init       = self.config['epsilon_init']           # 1 = 100% random actions
        self.epsilon_decay      = self.config['epsilon_decay']          # epsilon decay rate
        self.epsilon_min        = self.config['epsilon_min']            # minimum epsilon value
        self.stop_on_reward     = self.config['stop_on_reward']         # stop training after reaching this number of rewards
        self.fc1_nodes          = self.config['fc1_nodes']
        self.env_make_params    = self.config.get('env_make_params',{}) # Get optional environment-specific parameters, default to empty dict
        self.enable_double_dqn  = self.config['enable_double_dqn']      # double dqn on/off flag
        self.enable_dueling_dqn = self.config['enable_dueling_dqn'] 


        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.MODEL_FILE = os.path.join(RES_DIR, f"{self.env_id}_model.pt")

    
    def run(self,is_training = True , render = False):

        env = gym.make(self.env_id, render_mode='human' if render else None, **self.env_make_params)

        num_actions = env.action_space.n
        state_dim = env.observation_space.shape[0]

        rewards_per_episode = [] # for plotting purpose

        policy_net = DQN(state_dim, num_actions, self.fc1_nodes, self.enable_dueling_dqn).to(device)

        if is_training:
            epsilon = self.epsilon_init
            memory = ReplayMemory(self.replay_memory_size)
            target_net = DQN(state_dim, num_actions, self.fc1_nodes, self.enable_dueling_dqn).to(device)
            target_net.load_state_dict(policy_net.state_dict())

            self.optimizer = torch.optim.Adam(policy_net.parameters(), lr=self.learning_rate_a)

            epsilon_hist = []

            step_sync = 0

            max_reward = float('-inf')

        else:

            policy_net.load_state_dict(torch.load(self.MODEL_FILE))

            policy_net.eval()

        for _ in itertools.count():
            state= env.reset()[0]
            episode_reward = 0

            state = torch.FloatTensor(state,dtype = torch.float, device=device)

            terminated = False

            while (not terminated and episode_reward < self.stop_on_reward):

                if render:
                    env.render()
                
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    action = torch.tensor(action,dtype = torch.int64, device=device)
                
                else:
                    action = policy_net(state.unsqueeze(dim=0)).squeeze().argmax()
                
                next_state, reward, terminated, truncated, _ = env.step(action.item())

                episode_reward += reward

                next_state = torch.FloatTensor(next_state,dtype = torch.float, device=device)
                reward = torch.tensor(reward, dtype=torch.float, device=device)

                if is_training:
                    memory.push(state, action, reward, next_state, terminated)
                    step_sync += 1
                
                state = next_state
            rewards_per_episode.append(episode_reward)

            if is_training:
                if episode_reward > max_reward:
                    max_reward = episode_reward
                    torch.save(policy_net.state_dict(), self.MODEL_FILE)
                
            
                if len(memory) >= self.mini_batch_size:
                    batch = memory.sample(self.mini_batch_size)
                    self.optimize(policy_net, target_net, batch)

                    epsilon = max(self.epsilon_min, epsilon * self.epsilon_decay)
                    epsilon_hist.append(epsilon)
                    if step_sync >= self.network_sync_rate:
                        target_net.load_state_dict(policy_net.state_dict())
                        step_sync = 0
        
        self.plot(rewards_per_episode, epsilon_hist)
                    
    
    def optimize(self, policy_net, target_net,mini_batch):
        states, actions, rewards, next_states , terminateds = zip(*mini_batch) 

        states = torch.stack(states)
        actions = torch.stack(actions)
        rewards = torch.stack(rewards)
        next_states = torch.stack(next_states)
        terminateds = torch.tensor(terminateds, dtype=torch.bool, device=device)

        with torch.no_grad():
            if self.enable_double_dqn:
                next_actions = policy_net(next_states).argmax(dim=1)
                next_q_values = target_net(next_states).gather(dim = 1, index = next_actions.unsqueeze(1)).squeeze()
            else:
                next_q_values = target_net(next_states).max(dim=1).values

            target_q_values = rewards + (1 - terminateds.float()) * self.discount_factor_g * next_q_values
        
        current_q_values = policy_net(states).gather(dim = 1, index = actions.unsqueeze(1)).squeeze()

        loss = self.loss_fn(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    

    def plot(self, rewards_per_episode, epsilon_hist):
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(rewards_per_episode)
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('Rewards per Episode')

        plt.subplot(1, 2, 2)
        plt.plot(epsilon_hist)
        plt.xlabel('Episode')
        plt.ylabel('Epsilon')
        plt.title('Epsilon Decay')

        plt.tight_layout()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        plot_file = os.path.join(RES_DIR, f"{self.env_id}_training_plot_{timestamp}.png")
        plt.savefig(plot_file)


                    


            