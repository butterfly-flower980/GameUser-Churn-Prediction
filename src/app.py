import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="游戏用户流失预测系统", layout="wide")

st.title("GameUser-Churn-Prediction 游戏用户流失预测与运营分析系统")

model = joblib.load("models/churn_model.pkl")
data = pd.read_csv("data/game_user_data.csv")

features = [
    "login_days_7d",
    "login_days_30d",
    "avg_session_minutes",
    "total_pay_amount",
    "pay_times",
    "level",
    "battle_times_7d",
    "friend_count",
    "days_since_last_login",
    "task_complete_rate",
]

st.subheader("一、用户数据概览")
st.dataframe(data.head(20))

col1, col2, col3 = st.columns(3)
col1.metric("用户总数", len(data))
col2.metric("整体流失率", f"{data['is_churn'].mean() * 100:.2f}%")
col3.metric("平均付费金额", f"{data['total_pay_amount'].mean():.2f}")

st.subheader("二、单用户流失风险预测")

with st.form("predict_form"):
    login_days_7d = st.slider("近7日登录天数", 0, 7, 3)
    login_days_30d = st.slider("近30日登录天数", 1, 30, 12)
    avg_session_minutes = st.slider("平均单次游戏时长", 1, 120, 30)
    total_pay_amount = st.slider("累计付费金额", 0, 2000, 100)
    pay_times = st.slider("付费次数", 0, 20, 2)
    level = st.slider("玩家等级", 1, 100, 30)
    battle_times_7d = st.slider("近7日战斗次数", 0, 80, 20)
    friend_count = st.slider("好友数量", 0, 100, 20)
    days_since_last_login = st.slider("距离上次登录天数", 0, 30, 5)
    task_complete_rate = st.slider("任务完成率", 0.0, 1.0, 0.5)

    submitted = st.form_submit_button("预测流失风险")

if submitted:
    sample = pd.DataFrame([[
        login_days_7d,
        login_days_30d,
        avg_session_minutes,
        total_pay_amount,
        pay_times,
        level,
        battle_times_7d,
        friend_count,
        days_since_last_login,
        task_complete_rate
    ]], columns=features)

    prob = model.predict_proba(sample)[0][1]

    st.subheader("预测结果")
    st.metric("流失风险概率", f"{prob * 100:.2f}%")

    if prob >= 0.7:
        st.error("高流失风险用户：建议发放召回礼包、限时任务奖励或个性化推送。")
    elif prob >= 0.4:
        st.warning("中等流失风险用户：建议提升任务引导、增加好友互动或推送活动提醒。")
    else:
        st.success("低流失风险用户：建议维持正常运营策略，可推荐进阶内容或付费礼包。")

st.subheader("三、特征重要性分析")

importance = pd.read_csv("models/feature_importance.csv")
st.bar_chart(importance.set_index("feature"))

st.subheader("四、运营分析结论")

st.write("""
根据模型特征重要性结果，影响用户流失的核心因素通常包括：
1. 距离上次登录天数；
2. 近7日登录天数；
3. 任务完成率；
4. 近7日战斗次数；
5. 平均游戏时长。

因此可以针对不同风险用户采取精细化运营策略：
- 对高风险用户：发放回流礼包、推送限时活动、降低任务门槛；
- 对中风险用户：增强任务引导、推荐好友组队玩法、推送成长奖励；
- 对低风险用户：推荐进阶玩法、个性化付费礼包和长期成长目标。
""")