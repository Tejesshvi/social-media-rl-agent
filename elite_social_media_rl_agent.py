"""
Elite Social Media RL Agent - PPO with Learning Rate Control
Enhanced with adaptive learning rate and modern UI
"""

import pygame
import numpy as np
import random
import pickle
from collections import deque, defaultdict

# Try PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
    print("✅ PyTorch loaded - Using PPO")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️ PyTorch not found - Using Q-Learning")

pygame.init()

# Constants
WIDTH, HEIGHT = 1600, 900
FPS = 30

# Colors
BG = (10, 10, 20)
CARD_BG = (25, 25, 40)
TEXT = (255, 255, 255)
TEXT_DIM = (160, 160, 180)
CYAN = (6, 182, 212)
PURPLE = (139, 92, 246)
PINK = (236, 72, 153)
GREEN = (34, 197, 94)
ORANGE = (249, 115, 22)
RED = (239, 68, 68)
YELLOW = (234, 179, 8)
BLUE = (59, 130, 246)

# Content Types
CONTENT_TYPES = [
    {'name': 'Educational', 'emoji': '📚', 'viral': 0.02, 'eng': 1.2, 'growth': 0.8, 'color': BLUE},
    {'name': 'Entertainment', 'emoji': '🎬', 'viral': 0.05, 'eng': 1.5, 'growth': 1.2, 'color': PINK},
    {'name': 'Meme', 'emoji': '😂', 'viral': 0.08, 'eng': 1.8, 'growth': 1.5, 'color': PURPLE},
    {'name': 'Lifestyle', 'emoji': '✨', 'viral': 0.03, 'eng': 1.1, 'growth': 1.0, 'color': YELLOW},
    {'name': 'Tech', 'emoji': '💻', 'viral': 0.04, 'eng': 1.3, 'growth': 0.9, 'color': CYAN},
]

ACTIONS = ['Post Edu', 'Post Ent', 'Post Meme', 'Post Life', 'Post Tech', 'Engage', 'Network', 'Rest']
ACTION_EMOJIS = ['📚', '🎬', '😂', '✨', '💻', '💬', '🤝', '⚡']
ACTION_COSTS = [25, 20, 15, 20, 25, 10, 15, 0]

# PPO Hyperparameters
INITIAL_LR = 0.0003
MIN_LR = 0.00001
LR_DECAY = 0.995
GAMMA = 0.99
CLIP = 0.2
MEMORY_SIZE = 1024

class ActorCritic(nn.Module):
    def __init__(self, state_size=10, action_size=8):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.actor = nn.Linear(128, action_size)
        self.critic = nn.Linear(128, 1)
    
    def forward(self, x):
        shared = self.shared(x)
        return self.actor(shared), self.critic(shared)
    
    def get_action(self, state):
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

class Environment:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.followers = 100
        self.likes = 50
        self.comments = 20
        self.energy = 100
        self.burnout = 0
        self.day = 0
        self.hour = 9
        self.posts = 0
        self.viral_count = 0
        self.content_counts = [0] * 5
        self.trend_strength = 1.0
        return self.get_state()
    
    def get_state(self):
        diversity = len([c for c in self.content_counts if c > 0]) / 5
        return np.array([
            self.followers / 5000,
            self.likes / 2000,
            self.comments / 1000,
            self.energy / 100,
            self.burnout,
            self.get_time_mult(),
            diversity,
            self.trend_strength / 2,
            self.posts / 50,
            self.viral_count / 10
        ], dtype=np.float32)
    
    def get_time_mult(self):
        if 9 <= self.hour <= 11 or 18 <= self.hour <= 21:
            return 1.5
        return 1.0
    
    def step(self, action):
        if self.energy < ACTION_COSTS[action]:
            return self.get_state(), -100, False
        
        self.energy -= ACTION_COSTS[action]
        reward = 0
        followers_before = self.followers
        
        # Update trend
        if random.random() < 0.01:
            self.trend_strength = random.uniform(1.2, 2.0)
        else:
            self.trend_strength = max(1.0, self.trend_strength * 0.995)
        
        # Content posting (actions 0-4)
        if action < 5:
            content = CONTENT_TYPES[action]
            self.posts += 1
            self.content_counts[action] += 1
            
            quality = (1 - self.burnout * 0.5) * (self.energy / 100) + random.uniform(-0.1, 0.1)
            quality = max(0.1, min(1.0, quality))
            
            time_mult = self.get_time_mult()
            trend_mult = self.trend_strength if action in [1, 2] else 1.0
            
            likes = int(self.followers * 0.2 * quality * time_mult * content['eng'] * trend_mult)
            comments = int(likes * 0.15)
            new_followers = int(likes * 0.04 * content['growth'])
            
            # Viral check
            if random.random() < content['viral'] and quality > 0.7:
                viral_mult = random.uniform(8, 12)
                likes = int(likes * viral_mult)
                comments = int(comments * viral_mult)
                new_followers = int(new_followers * viral_mult)
                self.viral_count += 1
                reward += 1000
            
            self.likes += likes
            self.comments += comments
            self.followers += new_followers
            
            reward += likes * 0.5 + comments * 2 + new_followers * 10
            self.burnout = min(1.0, self.burnout + 0.05)
            
        elif action == 5:  # Engage
            boost = int((20 + random.random() * 20) * self.get_time_mult())
            self.followers += boost
            self.likes += int(boost * 1.5)
            reward = boost * 5
            self.burnout = min(1.0, self.burnout + 0.03)
            
        elif action == 6:  # Network
            boost = int((25 + random.random() * 25) * self.get_time_mult())
            self.followers += boost
            reward = boost * 6
            self.burnout = min(1.0, self.burnout + 0.04)
            
        elif action == 7:  # Rest
            self.energy = min(100, self.energy + 50)
            self.burnout = max(0, self.burnout - 0.2)
            reward = 30
            self.followers += random.randint(1, 3)
        
        # Bonus rewards
        follower_gain = (self.followers - followers_before) * 8
        sustainability = 100 if self.energy > 30 and self.burnout < 0.7 else -50
        diversity = (len([c for c in self.content_counts if c > 0]) / 5) * 50
        
        total_reward = follower_gain * 0.4 + reward * 0.3 + sustainability * 0.2 + diversity * 0.1
        
        # Time advance
        self.hour = (self.hour + 1) % 24
        if self.hour == 0:
            self.day += 1
        
        done = self.followers > 10000 or self.day > 30 or self.burnout > 0.9
        
        return self.get_state(), total_reward, done

class PPOAgent:
    def __init__(self, use_ppo=True):
        self.use_ppo = use_ppo and TORCH_AVAILABLE
        
        if self.use_ppo:
            self.policy = ActorCritic()
            self.learning_rate = INITIAL_LR
            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.learning_rate)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=LR_DECAY)
            self.memory = {'states': [], 'actions': [], 'log_probs': [], 'values': [], 'rewards': [], 'dones': []}
            self.policy_losses = deque(maxlen=100)
            self.value_losses = deque(maxlen=100)
        else:
            self.q_table = defaultdict(lambda: [0.0] * 8)
            self.learning_rate = 0.1
        
        self.episode = 0
        self.total_reward = 0
        self.episode_rewards = []
        self.action_counts = [0] * 8
        self.recent_actions = deque(maxlen=10)
        self.lr_history = [self.learning_rate]
        self.training_steps = 0
    
    def select_action(self, state):
        if self.use_ppo:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0)
                action, log_prob, value = self.policy.get_action(state_t)
                return action, log_prob, value
        else:
            if random.random() < 0.1:
                return random.randint(0, 7), 0, 0
            state_key = f"{int(state[0]*10)}_{int(state[3]*10)}"
            return np.argmax(self.q_table[state_key]), 0, 0
    
    def store(self, state, action, log_prob, value, reward, done):
        if self.use_ppo:
            self.memory['states'].append(state)
            self.memory['actions'].append(action)
            self.memory['log_probs'].append(log_prob)
            self.memory['values'].append(value)
            self.memory['rewards'].append(reward)
            self.memory['dones'].append(done)
        else:
            state_key = f"{int(state[0]*10)}_{int(state[3]*10)}"
            current_q = self.q_table[state_key][action]
            max_next_q = max(self.q_table[state_key])
            self.q_table[state_key][action] = current_q + self.learning_rate * (reward + GAMMA * max_next_q - current_q)
    
    def train(self):
        if not self.use_ppo or len(self.memory['states']) < 64:
            return
        
        self.training_steps += 1
        
        # Get data
        states = torch.FloatTensor(np.array(self.memory['states']))
        actions = torch.LongTensor(self.memory['actions'])
        old_log_probs = torch.FloatTensor(self.memory['log_probs'])
        rewards = self.memory['rewards']
        dones = self.memory['dones']
        values = self.memory['values']
        
        # Calculate returns
        returns = []
        R = 0
        for r, d in zip(reversed(rewards), reversed(dones)):
            R = r + GAMMA * R * (1 - d)
            returns.insert(0, R)
        returns = torch.FloatTensor(returns)
        
        # Calculate advantages
        values_t = torch.FloatTensor(values)
        advantages = returns - values_t
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        for _ in range(4):
            logits, new_values = self.policy(states)
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            new_log_probs = dist.log_prob(actions)
            
            # Policy loss
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # Value loss
            value_loss = F.mse_loss(new_values.squeeze(), returns)
            
            # Total loss
            loss = policy_loss + 0.5 * value_loss
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
            
            # Track losses
            self.policy_losses.append(policy_loss.item())
            self.value_losses.append(value_loss.item())
        
        # Update learning rate
        self.scheduler.step()
        self.learning_rate = self.optimizer.param_groups[0]['lr']
        self.lr_history.append(self.learning_rate)
        
        # Clear memory
        for key in self.memory:
            self.memory[key].clear()
    
    def adjust_learning_rate(self, factor):
        """Manually adjust learning rate"""
        if self.use_ppo:
            new_lr = max(MIN_LR, min(INITIAL_LR, self.learning_rate * factor))
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = new_lr
            self.learning_rate = new_lr
            self.lr_history.append(self.learning_rate)
        else:
            self.learning_rate = max(0.01, min(0.5, self.learning_rate * factor))
    
    def save(self):
        data = {
            'episode': self.episode, 
            'rewards': self.episode_rewards, 
            'counts': self.action_counts,
            'learning_rate': self.learning_rate,
            'lr_history': list(self.lr_history),
            'training_steps': self.training_steps
        }
        if self.use_ppo:
            data['policy'] = self.policy.state_dict()
            data['optimizer'] = self.optimizer.state_dict()
        else:
            data['q_table'] = dict(self.q_table)
        
        with open('social_rl_model.pkl', 'wb') as f:
            pickle.dump(data, f)
        print(f"✅ Model saved! (LR: {self.learning_rate:.6f})")
    
    def load(self):
        try:
            with open('social_rl_model.pkl', 'rb') as f:
                data = pickle.load(f)
            self.episode = data['episode']
            self.episode_rewards = data['rewards']
            self.action_counts = data['counts']
            self.learning_rate = data.get('learning_rate', INITIAL_LR)
            self.lr_history = deque(data.get('lr_history', [self.learning_rate]), maxlen=100)
            self.training_steps = data.get('training_steps', 0)
            
            if self.use_ppo and 'policy' in data:
                self.policy.load_state_dict(data['policy'])
                if 'optimizer' in data:
                    self.optimizer.load_state_dict(data['optimizer'])
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self.learning_rate
            elif 'q_table' in data:
                self.q_table = defaultdict(lambda: [0.0] * 8, data['q_table'])
            print(f"✅ Model loaded! (LR: {self.learning_rate:.6f})")
        except:
            print("❌ No saved model found")

def draw_rect(surf, x, y, w, h, color, radius=10):
    pygame.draw.rect(surf, color, (x, y, w, h), border_radius=radius)

def draw_text(surf, text, x, y, size=20, color=TEXT, bold=False):
    font = pygame.font.Font(None, size)
    if bold:
        font.set_bold(True)
    surf.blit(font.render(str(text), True, color), (x, y))

def draw_card(surf, x, y, w, h, label, value, emoji, color):
    draw_rect(surf, x, y, w, h, CARD_BG)
    pygame.draw.rect(surf, color, (x, y, w, h), 2, border_radius=10)
    draw_text(surf, emoji, x+10, y+10, 28)
    draw_text(surf, label, x+50, y+15, 14, TEXT_DIM)
    draw_text(surf, value, x+10, y+45, 30, TEXT, True)

def draw_button(surf, x, y, w, h, text, color, hover):
    c = tuple(min(c+20, 255) for c in color) if hover else color
    draw_rect(surf, x, y, w, h, c)
    pygame.draw.rect(surf, color, (x, y, w, h), 2, border_radius=8)
    text_w = len(text) * 5
    draw_text(surf, text, x+w//2-text_w, y+h//2-8, 18, TEXT, True)
    return pygame.Rect(x, y, w, h)

def draw_bar(surf, x, y, w, h, value, max_val, color):
    draw_rect(surf, x, y, w, h, (40, 40, 60))
    if max_val > 0:
        prog_w = int(w * min(value / max_val, 1.0))
        draw_rect(surf, x, y, prog_w, h, color)

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("🚀 Elite Social Media RL Agent")
    clock = pygame.time.Clock()
    
    env = Environment()
    agent = PPOAgent(use_ppo=TORCH_AVAILABLE)
    state = env.reset()
    episode_reward = 0
    is_training = False
    speed = 1
    
    buttons = {}
    
    running = True
    while running:
        mouse = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.MOUSEBUTTONDOWN:
                if 'train' in buttons and buttons['train'].collidepoint(mouse):
                    is_training = not is_training
                if 'reset' in buttons and buttons['reset'].collidepoint(mouse):
                    env = Environment()
                    agent = PPOAgent(use_ppo=TORCH_AVAILABLE)
                    state = env.reset()
                    episode_reward = 0
                if 'save' in buttons and buttons['save'].collidepoint(mouse):
                    agent.save()
                if 'load' in buttons and buttons['load'].collidepoint(mouse):
                    agent.load()
                if 'speed' in buttons and buttons['speed'].collidepoint(mouse):
                    speed = (speed % 5) + 1
                if 'lr_up' in buttons and buttons['lr_up'].collidepoint(mouse):
                    agent.adjust_learning_rate(1.5)
                if 'lr_down' in buttons and buttons['lr_down'].collidepoint(mouse):
                    agent.adjust_learning_rate(0.67)
        
        # Training
        if is_training:
            for _ in range(speed):
                action, log_prob, value = agent.select_action(state)
                next_state, reward, done = env.step(action)
                
                agent.store(state, action, log_prob, value, reward, done)
                agent.action_counts[action] += 1
                agent.recent_actions.append((action, int(reward)))
                
                state = next_state
                episode_reward += reward
                agent.total_reward += reward
                
                if agent.use_ppo and len(agent.memory['states']) >= MEMORY_SIZE:
                    agent.train()
                
                if done:
                    agent.episode += 1
                    agent.episode_rewards.append(episode_reward)
                    state = env.reset()
                    episode_reward = 0
        
        # Render
        screen.fill(BG)
        
        # Header
        draw_rect(screen, 10, 10, WIDTH-20, 80, CARD_BG)
        pygame.draw.rect(screen, PURPLE, (10, 10, WIDTH-20, 80), 3, border_radius=10)
        draw_text(screen, "🚀 ELITE SOCIAL MEDIA RL AGENT", 30, 25, 36, TEXT, True)
        model = "PPO" if agent.use_ppo else "Q-Learning"
        draw_text(screen, f"Algorithm: {model} | Episode: {agent.episode} | Training Steps: {agent.training_steps}", 
                 30, 60, 16, TEXT_DIM)
        
        # Buttons
        buttons['train'] = draw_button(screen, WIDTH-630, 20, 140, 50, "⏸ PAUSE" if is_training else "▶ TRAIN",
                                      RED if is_training else GREEN, 'train' in buttons and buttons['train'].collidepoint(mouse))
        buttons['reset'] = draw_button(screen, WIDTH-475, 20, 140, 50, "↻ RESET", ORANGE,
                                      'reset' in buttons and buttons['reset'].collidepoint(mouse))
        buttons['save'] = draw_button(screen, WIDTH-320, 20, 140, 50, "💾 SAVE", BLUE,
                                     'save' in buttons and buttons['save'].collidepoint(mouse))
        buttons['load'] = draw_button(screen, WIDTH-165, 20, 140, 50, "📂 LOAD", PURPLE,
                                     'load' in buttons and buttons['load'].collidepoint(mouse))
        
        # Metrics
        y = 105
        w, h = 185, 90
        draw_card(screen, 15, y, w, h, "Followers", f"{env.followers:,}", "👥", BLUE)
        draw_card(screen, 215, y, w, h, "Likes", f"{env.likes:,}", "❤️", PINK)
        draw_card(screen, 415, y, w, h, "Comments", f"{env.comments:,}", "💬", PURPLE)
        draw_card(screen, 615, y, w, h, "Energy", f"{int(env.energy)}%", "⚡", GREEN)
        draw_card(screen, 815, y, w, h, "Burnout", f"{int(env.burnout*100)}%", "🔥", RED)
        draw_card(screen, 1015, y, w, h, "Viral", f"{env.viral_count}", "🚀", YELLOW)
        draw_card(screen, 1215, y, w, h, "Day", f"{env.day}", "📅", CYAN)
        draw_card(screen, 1415, y, w, h, "Posts", f"{env.posts}", "📝", ORANGE)
        
        # Stats Row 1
        y = 210
        draw_rect(screen, 15, y, 380, 60, CARD_BG)
        pygame.draw.rect(screen, CYAN, (15, y, 380, 60), 2, border_radius=10)
        draw_text(screen, "Episode Reward", 30, y+12, 14, TEXT_DIM)
        draw_text(screen, f"{episode_reward:.0f}", 30, y+32, 24, CYAN, True)
        
        draw_rect(screen, 410, y, 380, 60, CARD_BG)
        pygame.draw.rect(screen, PURPLE, (410, y, 380, 60), 2, border_radius=10)
        draw_text(screen, "Total Reward", 425, y+12, 14, TEXT_DIM)
        draw_text(screen, f"{agent.total_reward:.0f}", 425, y+32, 24, PURPLE, True)
        
        draw_rect(screen, 805, y, 380, 60, CARD_BG)
        pygame.draw.rect(screen, YELLOW, (805, y, 380, 60), 2, border_radius=10)
        draw_text(screen, f"Speed: {speed}x", 820, y+12, 14, TEXT_DIM)
        buttons['speed'] = draw_button(screen, 980, y+10, 190, 40, f"⚡ {speed}x SPEED", YELLOW,
                                      'speed' in buttons and buttons['speed'].collidepoint(mouse))
        
        draw_rect(screen, 1200, y, 415, 60, CARD_BG)
        pygame.draw.rect(screen, ORANGE, (1200, y, 415, 60), 2, border_radius=10)
        draw_text(screen, f"Time: {env.hour:02d}:00", 1215, y+12, 14, TEXT_DIM)
        draw_text(screen, f"Mult: {env.get_time_mult():.1f}x", 1215, y+35, 18, ORANGE)
        
        # Learning Rate Control
        y = 285
        draw_rect(screen, 15, y, 790, 70, CARD_BG)
        pygame.draw.rect(screen, GREEN, (15, y, 790, 70), 2, border_radius=10)
        draw_text(screen, "🎓 Learning Rate", 30, y+12, 20, TEXT, True)
        draw_text(screen, f"{agent.learning_rate:.6f}", 30, y+38, 22, GREEN, True)
        
        # LR Adjustment buttons
        buttons['lr_down'] = draw_button(screen, 250, y+15, 120, 40, "↓ Decrease", RED,
                                        'lr_down' in buttons and buttons['lr_down'].collidepoint(mouse))
        buttons['lr_up'] = draw_button(screen, 385, y+15, 120, 40, "↑ Increase", GREEN,
                                      'lr_up' in buttons and buttons['lr_up'].collidepoint(mouse))
        
        # LR Progress bar
        lr_progress = (agent.learning_rate - MIN_LR) / (INITIAL_LR - MIN_LR)
        draw_text(screen, "Progress:", 530, y+20, 14, TEXT_DIM)
        draw_bar(screen, 530, y+40, 260, 15, lr_progress, 1.0, GREEN)
        
        # Loss Display (PPO only)
        if agent.use_ppo and len(agent.policy_losses) > 0:
            draw_rect(screen, 820, y, 380, 70, CARD_BG)
            pygame.draw.rect(screen, PINK, (820, y, 380, 70), 2, border_radius=10)
            draw_text(screen, "📉 Losses", 835, y+12, 18, TEXT, True)
            avg_policy = np.mean(list(agent.policy_losses)[-20:])
            avg_value = np.mean(list(agent.value_losses)[-20:])
            draw_text(screen, f"Policy: {avg_policy:.4f}", 835, y+38, 14, PINK)
            draw_text(screen, f"Value: {avg_value:.4f}", 1040, y+38, 14, CYAN)
        
        # Trend Display
        draw_rect(screen, 1215, y, 400, 70, CARD_BG)
        pygame.draw.rect(screen, YELLOW, (1215, y, 400, 70), 2, border_radius=10)
        draw_text(screen, "🔥 Trend", 1230, y+12, 18, TEXT, True)
        draw_text(screen, f"Strength: {env.trend_strength:.2f}x", 1230, y+40, 16, YELLOW)
        draw_bar(screen, 1380, y+42, 220, 12, env.trend_strength, 2.0, YELLOW)
        
        # Recent Actions
        y = 370
        draw_rect(screen, 15, y, 600, 290, CARD_BG)
        pygame.draw.rect(screen, GREEN, (15, y, 600, 290), 2, border_radius=10)
        draw_text(screen, "🎮 Recent Actions", 30, y+12, 22, TEXT, True)
        
        ay = y + 50
        for action, reward in list(agent.recent_actions)[-8:]:
            emoji = ACTION_EMOJIS[action]
            name = ACTIONS[action]
            r_color = GREEN if reward > 100 else YELLOW if reward > 50 else TEXT_DIM if reward > 0 else RED
            r_text = f"+{reward}" if reward >= 0 else f"{reward}"
            draw_text(screen, f"{emoji} {name}", 30, ay, 18, TEXT)
            draw_text(screen, r_text, 450, ay, 18, r_color, True)
            ay += 32
        
        # Content Distribution
        draw_rect(screen, 630, y, 585, 290, CARD_BG)
        pygame.draw.rect(screen, PINK, (630, y, 585, 290), 2, border_radius=10)
        draw_text(screen, "📊 Content Distribution", 645, y+12, 22, TEXT, True)
        
        total = sum(env.content_counts)
        cy = y + 55
        for i, content in enumerate(CONTENT_TYPES):
            count = env.content_counts[i]
            pct = (count / total * 100) if total > 0 else 0
            draw_text(screen, f"{content['emoji']} {content['name']}", 650, cy, 16, TEXT)
            draw_bar(screen, 820, cy, 340, 20, count, max(total, 1), content['color'])
            draw_text(screen, f"{pct:.0f}%", 1170, cy, 14, TEXT_DIM)
            cy += 50
        
        # Action Distribution
        y = 675
        draw_rect(screen, 15, y, 585, 215, CARD_BG)
        pygame.draw.rect(screen, PURPLE, (15, y, 585, 215), 2, border_radius=10)
        draw_text(screen, "🎯 Action Distribution", 30, y+12, 22, TEXT, True)
        
        total_acts = sum(agent.action_counts)
        colors = [BLUE, PINK, PURPLE, YELLOW, CYAN, GREEN, ORANGE, RED]
        ay = y + 50
        for i in range(8):
            count = agent.action_counts[i]
            pct = (count / total_acts * 100) if total_acts > 0 else 0
            draw_text(screen, f"{ACTION_EMOJIS[i]} {ACTIONS[i]}", 30, ay, 14, TEXT)
            draw_bar(screen, 160, ay, 330, 16, count, max(total_acts, 1), colors[i])
            draw_text(screen, f"{pct:.0f}%", 500, ay, 12, TEXT_DIM)
            ay += 22
        
        # Learning Progress
        draw_rect(screen, 615, y, 600, 215, CARD_BG)
        pygame.draw.rect(screen, CYAN, (615, y, 600, 215), 2, border_radius=10)
        draw_text(screen, "📈 Episode Rewards", 630, y+12, 22, TEXT, True)
        
        if len(agent.episode_rewards) > 1:
            rewards = agent.episode_rewards[-40:]
            max_r = max(rewards) if rewards else 1
            min_r = min(rewards) if rewards else 0
            range_r = max_r - min_r if max_r != min_r else 1
            
            cx, cy_chart = 635, y + 55
            cw, ch = 570, 135
            
            # Draw grid
            for i in range(5):
                gy = cy_chart + (i * ch // 4)
                pygame.draw.line(screen, (40, 40, 60), (cx, gy), (cx + cw, gy), 1)
            
            points = []
            for i, r in enumerate(rewards):
                px = cx + (i / (len(rewards) - 1)) * cw if len(rewards) > 1 else cx
                py = cy_chart + ch - ((r - min_r) / range_r) * ch
                points.append((px, py))
            
            if len(points) > 1:
                pygame.draw.lines(screen, CYAN, False, points, 3)
                for i, p in enumerate(points):
                    if i == len(points) - 1 or rewards[i] > max(rewards) * 0.9:
                        pygame.draw.circle(screen, CYAN, (int(p[0]), int(p[1])), 5)
            
            # Stats
            draw_text(screen, f"Max: {max_r:.0f}", 640, y+195, 12, GREEN)
            draw_text(screen, f"Min: {min_r:.0f}", 770, y+195, 12, RED)
            draw_text(screen, f"Avg: {np.mean(rewards):.0f}", 900, y+195, 12, YELLOW)
            draw_text(screen, f"Last: {rewards[-1]:.0f}", 1040, y+195, 12, CYAN)
        else:
            draw_text(screen, "Waiting for episode data...", 780, y+120, 18, TEXT_DIM)
        
        # Learning Rate History
        y_lr = 675
        draw_rect(screen, 1230, y_lr, 385, 215, CARD_BG)
        pygame.draw.rect(screen, GREEN, (1230, y_lr, 385, 215), 2, border_radius=10)
        draw_text(screen, "🎓 LR History", 1245, y_lr+12, 22, TEXT, True)
        
        if len(agent.lr_history) > 1:
            lr_vals = list(agent.lr_history)[-40:]
            max_lr = max(lr_vals)
            min_lr = min(lr_vals)
            range_lr = max_lr - min_lr if max_lr != min_lr else 0.0001
            
            cx, cy_lr = 1250, y_lr + 55
            cw, ch = 345, 125
            
            # Draw grid
            for i in range(4):
                gy = cy_lr + (i * ch // 3)
                pygame.draw.line(screen, (40, 40, 60), (cx, gy), (cx + cw, gy), 1)
            
            points = []
            for i, lr in enumerate(lr_vals):
                px = cx + (i / (len(lr_vals) - 1)) * cw if len(lr_vals) > 1 else cx
                py = cy_lr + ch - ((lr - min_lr) / range_lr) * ch
                points.append((px, py))
            
            if len(points) > 1:
                pygame.draw.lines(screen, GREEN, False, points, 2)
                pygame.draw.circle(screen, GREEN, (int(points[-1][0]), int(points[-1][1])), 4)
            
            # LR Stats
            draw_text(screen, f"Current: {agent.learning_rate:.6f}", 1255, y_lr+188, 11, GREEN, True)
            draw_text(screen, f"Initial: {INITIAL_LR:.6f}", 1255, y_lr+202, 10, TEXT_DIM)
        else:
            draw_text(screen, "Learning rate tracking...", 1300, y_lr+120, 14, TEXT_DIM)
        
        # Status Footer
        status_y = HEIGHT - 10
        status_text = f"{'🟢 TRAINING' if is_training else '⚪ PAUSED'} | "
        status_text += f"Ep: {agent.episode} | "
        status_text += f"LR: {agent.learning_rate:.6f} | "
        
        if len(agent.episode_rewards) > 0:
            last_reward = agent.episode_rewards[-1]
            if last_reward > 5000:
                status_text += "🔥 EXCELLENT!"
            elif last_reward > 2000:
                status_text += "⭐ GOOD"
            else:
                status_text += "📈 Learning..."
        
        draw_text(screen, status_text, 15, status_y, 16, TEXT_DIM if not is_training else GREEN)
        
        pygame.display.flip()
        clock.tick(FPS)
    
    if agent.episode > 0:
        agent.save()
    
    pygame.quit()

if __name__ == "__main__":
    print("="*70)
    print("🚀 ELITE SOCIAL MEDIA RL AGENT - PPO with Learning Rate Control")
    print("="*70)
    print()
    if TORCH_AVAILABLE:
        print("✅ Using PPO Algorithm with Adaptive Learning Rate")
        print(f"📊 Initial LR: {INITIAL_LR}")
        print(f"📊 Min LR: {MIN_LR}")
        print(f"📊 LR Decay: {LR_DECAY}")
    else:
        print("⚠️ Using Q-Learning (Install PyTorch for PPO)")
    print()
    print("🎮 CONTROLS:")
    print("  ▶️  TRAIN - Start/pause training")
    print("  ↻  RESET - Reset environment and agent")
    print("  💾 SAVE - Save model and learning rate")
    print("  📂 LOAD - Load saved model")
    print("  ⚡ SPEED - Change training speed (1x-5x)")
    print("  ↑  Increase LR - Manually increase learning rate")
    print("  ↓  Decrease LR - Manually decrease learning rate")
    print()
    print("🎓 LEARNING RATE FEATURES:")
    print("  • Automatic decay with exponential scheduler")
    print("  • Manual adjustment via UI buttons")
    print("  • Real-time LR history visualization")
    print("  • Policy and value loss tracking (PPO)")
    print("  • Saved/loaded with model checkpoints")
    print()
    print("💡 TIPS:")
    print("  • Higher LR = faster learning but less stable")
    print("  • Lower LR = more stable but slower learning")
    print("  • Watch loss values to judge stability")
    print("  • Decrease LR if training becomes unstable")
    print()
    print("="*70)
    print()
    
    main()
    