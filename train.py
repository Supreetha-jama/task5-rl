import os
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

OUT = "/data/task5"
os.makedirs(OUT, exist_ok=True)

env = Monitor(gym.make("CarRacing-v3"), f"{OUT}/monitor")
model = PPO("CnnPolicy", env, verbose=1, tensorboard_log=f"{OUT}/tb", device="cuda")
model.learn(total_timesteps=200_000)
model.save(f"{OUT}/ppo_carracing")
print("Done training")
