import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 5000

data = pd.DataFrame({
    "user_id": range(1, n + 1),
    "login_days_7d": np.random.randint(0, 8, n),
    "login_days_30d": np.random.randint(1, 31, n),
    "avg_session_minutes": np.random.normal(35, 15, n).clip(1, 120),
    "total_pay_amount": np.random.exponential(80, n).clip(0, 2000),
    "pay_times": np.random.poisson(2, n),
    "level": np.random.randint(1, 101, n),
    "battle_times_7d": np.random.randint(0, 80, n),
    "friend_count": np.random.randint(0, 100, n),
    "days_since_last_login": np.random.randint(0, 30, n),
    "task_complete_rate": np.random.uniform(0, 1, n),
})

# 构造流失概率：最近登录少、距离上次登录久、活跃低、任务完成率低，更容易流失
score = (
    0.12 * data["days_since_last_login"]
    - 0.25 * data["login_days_7d"]
    - 0.015 * data["avg_session_minutes"]
    - 0.02 * data["battle_times_7d"]
    - 1.5 * data["task_complete_rate"]
    - 0.002 * data["total_pay_amount"]
    + np.random.normal(0, 1, n)
)

prob = 1 / (1 + np.exp(-score))
data["is_churn"] = (prob > 0.5).astype(int)

os.makedirs("data", exist_ok=True)
data.to_csv("data/game_user_data.csv", index=False, encoding="utf-8-sig")

print("数据生成完成：data/game_user_data.csv")
print(data.head())
print("流失率：", data["is_churn"].mean())