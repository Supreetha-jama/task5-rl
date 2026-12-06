import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("monitor.csv", skiprows=1)
plt.plot(df["r"], alpha=0.4, label="Episode reward")
plt.plot(df["r"].rolling(10).mean(), label="10-episode average")
plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("PPO on CarRacing-v3")
plt.legend()
plt.savefig("reward_plot.png", dpi=150)
print("Saved reward_plot.png")
