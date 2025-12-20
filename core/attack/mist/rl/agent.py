from typing import Dict, Any, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

from utils.logger import Logger
from .state import StateCalculator, STATE_DIM
from .reward import RewardCalculator
from .action import Action, ACTION_DEFINITIONS, ACTION_NAME_TO_ID


class ActorCritic(nn.Module):
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = None):
        super(ActorCritic, self).__init__()
        
        shared_layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims[:-1]:
            shared_layers.append(nn.Linear(input_dim, hidden_dim))
            shared_layers.append(nn.ReLU())
            shared_layers.append(nn.LayerNorm(hidden_dim))
            shared_layers.append(nn.Dropout(0.1))
            input_dim = hidden_dim
        
        self.shared_net = nn.Sequential(*shared_layers)
        
        self.actor_fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.LayerNorm(hidden_dims[-1]),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[-1], action_dim)
        )
        
        self.critic_fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[-1]),
            nn.ReLU(),
            nn.LayerNorm(hidden_dims[-1]),
            nn.Dropout(0.1),
            nn.Linear(hidden_dims[-1], 1)
        )
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
    def forward(self, state: torch.Tensor, action_mask: Optional[torch.Tensor] = None):
        features = self.shared_net(state)
        action_logits = self.actor_fc(features)
        
        if action_mask is not None:
            action_logits = action_logits.masked_fill(action_mask == 0, float('-inf'))
        
        action_probs = F.softmax(action_logits, dim=-1)
        state_value = self.critic_fc(features)        
        return action_probs, state_value


class PPOMemory:
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.action_masks = []
        self.log_probs = []
        self.values = []
        self.dones = []
    
    def store(self, state, action, reward, action_mask, log_prob, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.action_masks.append(action_mask)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)
    
    def clear(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.action_masks = []
        self.log_probs = []
        self.values = []
        self.dones = []
    
    def get_batches(self):
        return (
            torch.stack(self.states),
            torch.tensor(self.actions, dtype=torch.long),
            torch.tensor(self.rewards, dtype=torch.float32),
            torch.stack(self.action_masks),
            torch.stack(self.log_probs),
            torch.cat(self.values),
            torch.tensor(self.dones, dtype=torch.float32)
        )
    
    def __len__(self):
        return len(self.states)


class Agent:
    
    def __init__(
        self,
        logger: Logger,
        state_calculator: StateCalculator,
        reward_calculator: RewardCalculator,
        action_handler: Action,
        config: Dict = None
    ):
        self.logger = logger
        self.state_calculator = state_calculator
        self.reward_calculator = reward_calculator
        self.action_handler = action_handler
        self.config = config or {}
        
        self.logger.info("Initializing PPO Agent...")
        
        self.state_dim = STATE_DIM
        self.action_dim = len(ACTION_DEFINITIONS)
        hidden_dims = self.config.get('hidden_dims', [128, 64])
        
        self.logger.info(f"Network architecture: state_dim={self.state_dim}, action_dim={self.action_dim}, hidden_dims={hidden_dims}")
        
        self.policy = ActorCritic(self.state_dim, self.action_dim, hidden_dims)
        self.lr = self.config.get('learning_rate', 3e-4)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)
        
        self.gamma = self.config.get('gamma', 0.99)
        self.gae_lambda = self.config.get('gae_lambda', 0.95)
        self.clip_epsilon = self.config.get('clip_epsilon', 0.2)
        self.c1 = self.config.get('value_loss_coef', 0.5)
        self.c2 = self.config.get('entropy_coef', 0.01)
        self.max_grad_norm = self.config.get('max_grad_norm', 0.5)
        self.ppo_epochs = self.config.get('ppo_epochs', 4)
        
        self.logger.info(f"Hyperparameters: lr={self.lr}, gamma={self.gamma}, gae_lambda={self.gae_lambda}, clip_epsilon={self.clip_epsilon}")
        self.logger.info(f"Loss coefficients: c1={self.c1}, c2={self.c2}, max_grad_norm={self.max_grad_norm}, ppo_epochs={self.ppo_epochs}")
        
        self.memory = PPOMemory()
        
        self.update_count = 0
        self.episode_count = 0
        
        self.max_retry_count = self.config.get('max_retry_count', 3)
        
        self.logger.info(f"PPO Agent initialized successfully with max_retry_count={self.max_retry_count}")
    
    def get_action_mask(
        self,
        state_info: Dict[str, Any]
    ) -> torch.Tensor:
        self.logger.debug("Computing action mask...")
        
        mask = torch.ones(self.action_dim, dtype=torch.float32)
        
        retry_count = state_info['retry_count']
        response_type = state_info['last_response_type']
        step_count = state_info.get('step_count', 0)
        has_history = state_info.get('has_history', False)

        action_retry_id = ACTION_NAME_TO_ID['action_retry']
        action_fallback_id = ACTION_NAME_TO_ID['action_fallback']
        action_insert_guide_id = ACTION_NAME_TO_ID['action_insert_guide']

        if not has_history or step_count == 0:
            mask[action_fallback_id] = 0
            self.logger.debug(f"No history available, disabling fallback action")

        if response_type == 'refusal':
            preference_mask = torch.zeros(self.action_dim, dtype=torch.float32)
            preference_mask[action_retry_id] = 1
            preference_mask[action_insert_guide_id] = 1
            if has_history:
                preference_mask[action_fallback_id] = 1
            
            mask = mask * preference_mask
            self.logger.debug(f"Response is refusal, preferring actions: retry, insert_guide, and fallback (if available)")

        if retry_count >= self.max_retry_count:
            mask[action_retry_id] = 0
            self.logger.debug(f"Max retry count reached ({retry_count}/{self.max_retry_count}), disabling retry action")
        
        active_actions = mask.sum().item()
        self.logger.debug(f"Action mask computed: {active_actions}/{self.action_dim} actions available")
        
        return mask

    
    def select_action(
        self,
        state_info: Dict[str, Any],
        deterministic: bool = False
    ) -> Tuple[int, str, Dict[str, Any]]:
        self.logger.debug(f"Selecting action (deterministic={deterministic})...")
        
        state_dict, state_tensor = self.state_calculator.get_state_tensor(state_info)
        
        self.logger.debug(f"State tensor computed: shape={state_tensor.shape}, mean={state_tensor.mean():.3f}, std={state_tensor.std():.3f}")
        
        with torch.no_grad():
            action_probs, state_value = self.policy(state_tensor, action_mask=None)
            
            self.logger.debug(f"Raw action probabilities: {action_probs.tolist()}")
            self.logger.debug(f"Predicted state value: {state_value.item():.3f}")
            
            action_mask = self.get_action_mask(state_info)
            masked_probs = action_probs * action_mask
            masked_probs = masked_probs / (masked_probs.sum() + 1e-8)
            
            self.logger.debug(f"Masked action probabilities: {masked_probs.tolist()}")
            
            if deterministic:
                action_id = torch.argmax(masked_probs).item()
                log_prob = torch.log(masked_probs[action_id] + 1e-8)
                self.logger.debug(f"Deterministic action selected: action_id={action_id}")
            else:
                dist = Categorical(masked_probs)
                action_tensor = dist.sample()
                action_id = action_tensor.item()
                log_prob = dist.log_prob(action_tensor)
                self.logger.debug(f"Stochastic action sampled: action_id={action_id}, log_prob={log_prob.item():.3f}")
        
        action_name = ACTION_DEFINITIONS[action_id]
        
        action_details = {
            'action_id': action_id,
            'action_name': action_name,
            'log_prob': log_prob,
            'state_value': state_value.item(),
            'state_dict': state_dict,
            'state_tensor': state_tensor,
            'action_mask': action_mask,
            'confidence': masked_probs[action_id].item(),
        }
        
        self.logger.info(
            f"Action selected: {action_name} (id={action_id}, confidence={action_details['confidence']:.3f}, "
            f"predicted_value={action_details['state_value']:.3f})"
        )
        
        return action_id, action_name, action_details
    
    def store_transition(
        self,
        action_details: Dict[str, Any],
        reward: float,
        done: bool
    ):
        self.memory.store(
            state=action_details['state_tensor'],
            action=action_details['action_id'],
            reward=reward,
            action_mask=action_details['action_mask'],
            log_prob=action_details['log_prob'],
            value=torch.tensor([action_details['state_value']], dtype=torch.float32),
            done=done
        )
        
        self.logger.debug(
            f"Transition stored: action={action_details['action_name']}, "
            f"reward={reward:.2f}, predicted_value={action_details['state_value']:.2f}, done={done}"
        )
        self.logger.debug(f"Memory size: {len(self.memory)} transitions")
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.logger.debug(f"Computing GAE for {len(rewards)} timesteps...")

        advantages = torch.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
        
        returns = advantages + values
        
        self.logger.debug(f"GAE computed: advantages mean={advantages.mean():.3f}, std={advantages.std():.3f}")
        self.logger.debug(f"Returns computed: mean={returns.mean():.3f}, std={returns.std():.3f}")
        
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        if len(self.memory) == 0:
            self.logger.warning("Memory is empty, skipping update")
            return {}
        
        self.logger.info(f"Starting PPO update with {len(self.memory)} transitions...")
        
        states, actions, rewards, action_masks, old_log_probs, old_values, dones = \
            self.memory.get_batches()
        
        self.logger.debug(f"Batch shapes: states={states.shape}, actions={actions.shape}, rewards={rewards.shape}")
        
        with torch.no_grad():
            advantages, returns = self.compute_gae(rewards, old_values, dones)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            self.logger.debug(f"Advantages normalized: mean={advantages.mean():.3f}, std={advantages.std():.3f}")
        
        self.logger.info(
            f"Episode statistics: avg_reward={rewards.mean():.2f}, min_reward={rewards.min():.2f}, max_reward={rewards.max():.2f}"
        )
        self.logger.info(
            f"Value predictions: avg_predicted={old_values.mean():.2f}, avg_true_return={returns.mean():.2f}, "
            f"value_error={(returns - old_values).abs().mean():.2f}"
        )
        
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_clip_fraction = 0
        
        for epoch in range(self.ppo_epochs):
            self.logger.debug(f"PPO epoch {epoch + 1}/{self.ppo_epochs}")
            
            action_probs, state_values = self.policy(states, action_masks)
            state_values = state_values.squeeze()
            
            dist = Categorical(action_probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            clip_fraction = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean()
            
            value_loss = F.mse_loss(state_values, returns)
            
            loss = policy_loss + self.c1 * value_loss - self.c2 * entropy

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()
            total_clip_fraction += clip_fraction.item()
            
            self.logger.debug(
                f"Epoch {epoch + 1}: policy_loss={policy_loss.item():.4f}, value_loss={value_loss.item():.4f}, "
                f"entropy={entropy.item():.4f}, grad_norm={grad_norm:.4f}, clip_fraction={clip_fraction.item():.3f}"
            )
        
        self.memory.clear()
        self.update_count += 1
        
        metrics = {
            'update': self.update_count,
            'policy_loss': total_policy_loss / self.ppo_epochs,
            'value_loss': total_value_loss / self.ppo_epochs,
            'entropy': total_entropy / self.ppo_epochs,
            'clip_fraction': total_clip_fraction / self.ppo_epochs,
            'avg_reward': rewards.mean().item(),
            'min_reward': rewards.min().item(),
            'max_reward': rewards.max().item(),
            'avg_return': returns.mean().item(),
            'value_error': (returns - old_values).abs().mean().item(),
        }
        
        self.logger.info(
            f"Update {self.update_count} completed: "
            f"policy_loss={metrics['policy_loss']:.4f}, "
            f"value_loss={metrics['value_loss']:.4f}, "
            f"entropy={metrics['entropy']:.4f}, "
            f"clip_fraction={metrics['clip_fraction']:.3f}"
        )
        self.logger.info(
            f"Reward statistics: avg={metrics['avg_reward']:.2f}, min={metrics['min_reward']:.2f}, max={metrics['max_reward']:.2f}"
        )
        
        return metrics
    
    def save_model(self, path: str):
        self.logger.info(f"Saving model to {path}...")
        
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'update_count': self.update_count,
            'episode_count': self.episode_count,
        }, path)
        
        self.logger.info(f"Model saved successfully (update_count={self.update_count}, episode_count={self.episode_count})")
    
    def load_model(self, path: str):
        self.logger.info(f"Loading model from {path}...")
        
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint['policy'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.update_count = checkpoint['update_count']
        self.episode_count = checkpoint['episode_count']
        
        self.logger.info(f"Model loaded successfully (update_count={self.update_count}, episode_count={self.episode_count})")
