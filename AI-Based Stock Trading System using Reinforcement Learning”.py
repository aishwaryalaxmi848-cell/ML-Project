import numpy as np
import random
import matplotlib.pyplot as plt

# ==============================
# ENVIRONMENT
# ==============================
class TradingEnv:
    def __init__(self, prices):
        self.prices = prices
        self.max_steps = len(prices) - 1
        self.reset()

    def reset(self):
        self.step_count = 0
        self.balance = 1000
        self.shares = 0
        self.current_price = self.prices[self.step_count]
        return self._get_state()

    def _get_state(self):
        return (self.current_price, self.balance, self.shares)

    def step(self, action):
        prev_value = self.balance + self.shares * self.current_price

        # Actions: 0=Hold, 1=Buy, 2=Sell
        if action == 1:  # Buy
            if self.balance >= self.current_price:
                self.shares += 1
                self.balance -= self.current_price

        elif action == 2:  # Sell
            if self.shares > 0:
                self.shares -= 1
                self.balance += self.current_price

        # Move forward
        self.step_count += 1
        self.current_price = self.prices[self.step_count]

        # Reward = change in total value
        current_value = self.balance + self.shares * self.current_price
        reward = current_value - prev_value

        done = self.step_count >= self.max_steps

        return self._get_state(), reward, done, {}

    def render(self):
        print(f"Step: {self.step_count}")
        print(f"Price: {self.current_price}")
        print(f"Balance: {self.balance}")
        print(f"Shares: {self.shares}")
        print("-" * 30)


# ==============================
# Q-LEARNING AGENT
# ==============================
q_table = {}

alpha = 0.1   # learning rate
gamma = 0.9   # discount factor
epsilon = 0.2 # exploration

def get_q(state, action):
    return q_table.get((state, action), 0)

def choose_action(state):
    if random.random() < epsilon:
        return random.randint(0, 2)
    return max(range(3), key=lambda a: get_q(state, a))


# ==============================
# MAIN TRAINING LOOP
# ==============================
if __name__ == "__main__":
    
    # Sample stock prices
    prices = [10, 12, 11, 15, 14, 18, 20, 17, 22, 25]

    env = TradingEnv(prices)

    episodes = 100
    rewards_list = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0

        while True:
            action = choose_action(state)
            next_state, reward, done, _ = env.step(action)

            # Q-learning update
            old_q = get_q(state, action)
            future_q = max(get_q(next_state, a) for a in range(3))

            new_q = old_q + alpha * (reward + gamma * future_q - old_q)
            q_table[(state, action)] = new_q

            state = next_state
            total_reward += reward

            if done:
                break

        rewards_list.append(total_reward)
        print(f"Episode {episode+1}: Total Reward = {total_reward}")

    # ==============================
    # PLOT RESULTS
    # ==============================
    plt.plot(rewards_list)
    plt.title("AI Learning Progress")
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.show()