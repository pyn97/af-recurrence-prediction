import streamlit as st
import pandas as pd
import numpy as np
import pickle
import xgboost as xgb

# ============================================
# 1. 页面配置
# ============================================
st.set_page_config(page_title="房颤术后复发风险预测", page_icon="🫀")

st.title("🫀 房颤射频消融术后复发风险预测系统")
st.markdown("基于 XGBoost 机器学习模型 (AUC 0.76)")
st.markdown("---")

# ============================================
# 2. 加载模型
# ============================================
@st.cache_resource
def load_model():
    with open('af_recurrence_model.pkl', 'rb') as f:
        data = pickle.load(f)
    return data

try:
    data = load_model()
    model = data["model"]
    feature_names = data["features"]
except FileNotFoundError:
    st.error("未找到模型文件！请确保 af_recurrence_model.pkl 在同一目录下。")
    st.stop()

# ============================================
# 3. 侧边栏：输入临床变量
# ============================================
st.sidebar.header("请输入患者临床指标")

def user_input_features():
    # --- 核心变量 (Top Features) ---
    # 1. 空白期复发 (3recur) - 您的研究重点
    recur_3m = st.sidebar.selectbox(
        "空白期(术后3个月内)是否复发? (3recur)",
        options=[0, 1],
        format_func=lambda x: "是 (Yes)" if x == 1 else "否 (No)"
    )
    
    # 2. 出院心律 (rhythm_discharge)
    # 假设数据中 0=窦律, 1=非窦律，请根据您Code表调整
    rhythm = st.sidebar.selectbox(
        "出院心律 (Rhythm at Discharge)",
        options=[0, 1],
        format_func=lambda x: "非窦律 (AF/AT)" if x == 1 else "窦性心律 (SR)"
    )
    
    # 3. 左房相关 (LAVi, LA diameter)
    lavi = st.sidebar.number_input("左房容积指数 (LAVi)", min_value=10.0, max_value=150.0, value=30.0)
    la_diam = st.sidebar.number_input("左房内径 (LAD, mm)", min_value=20.0, max_value=80.0, value=35.0)
    
    # 4. 基础信息
    age = st.sidebar.slider("年龄 (Age)", 18, 100, 60)
    
    # 5. 化验指标 (注意：这里输入原始值，代码里自动做 Log 变换)
    bnp_raw = st.sidebar.number_input("BNP (pg/mL)", 0.0, 10000.0, 100.0)
    hscrp_raw = st.sidebar.number_input("hs-CRP (mg/L)", 0.0, 200.0, 1.0)
    cr_raw = st.sidebar.number_input("肌酐 Cr (umol/L)", 20.0, 1000.0, 80.0)
    
    # --- 组装成 DataFrame ---
    # 注意：这里的列名必须和您训练时的列名一模一样！
    # 如果您训练时用了全变量，这里需要补齐其他变量（可以用中位数填充默认值）
    
    data = {
        '3recur': recur_3m,
        'rhythm_discharge': rhythm,
        'lavi': lavi,
        'lvedd': la_diam, # 假设对应 lvedd 或 la_diam
        'age': age,
        # 自动计算 Log 变换 (复现特征工程)
        'log_BNP': np.log1p(bnp_raw),
        'log_hsCRP': np.log1p(hscrp_raw),
        'log_Cr': np.log1p(cr_raw),
        
        # ... 其他变量如果没有输入，需要给默认值，否则模型会报错 ...
        # 这里为了演示，我先填0，实际部署时要填训练集的平均值
        'energy_2.0': 0, 
        'AFlu': 0,
        'Stroke': 0,
        # ...以此类推...
    }
    
    # 为了防止报错，我们创建一个包含所有训练特征的空DataFrame，然后填入用户输入
    features = pd.DataFrame([data])
    
    # 补齐缺失的列 (用0填充，或者用您训练集的均值填充)
    for col in feature_names:
        if col not in features.columns:
            features[col] = 0  # 简化处理：默认其他未填项为0
            
    # 确保列顺序一致
    features = features[feature_names]
    
    return features

input_df = user_input_features()

# ============================================
# 4. 主界面：显示结果
# ============================================

st.subheader("患者临床数据概览")
st.write(input_df)

if st.button('🚀 开始预测 (Predict)'):
    # 预测概率
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)[:, 1][0]
    
    st.subheader("预测结果")
    
    # 进度条展示概率
    st.progress(float(probability))
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(label="12个月复发概率", value=f"{probability*100:.2f}%")
        
    with col2:
        if probability > 0.5:
            st.error("⚠️ 高危 (High Risk)")
            st.write("建议：密切随访，考虑加强抗心律失常药物或再次评估。")
        else:
            st.success("✅ 低危 (Low Risk)")
            st.write("建议：常规随访。")

    # SHAP 解释 (可选，作为高级功能)
    with st.expander("查看 AI 判定依据 (SHAP Force Plot)"):
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_df)
        st.pyplot(shap.force_plot(explainer.expected_value, shap_values[0,:], input_df.iloc[0,:], matplotlib=True))

st.info("注：本模型仅供科研参考，不作为临床诊断的唯一依据。")