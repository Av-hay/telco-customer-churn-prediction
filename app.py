import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer will churn using Machine Learning")

MODELS_DIR = "models"

@st.cache_resource
def load_assets():
    """Load all trained models"""
    models = {
        "Logistic Regression (Best)": joblib.load(os.path.join(MODELS_DIR, "logistic_regression_smote.pkl")),
        "Random Forest": joblib.load(os.path.join(MODELS_DIR, "random_forest_smote.pkl")),
        "Decision Tree": joblib.load(os.path.join(MODELS_DIR, "decision_tree_smote.pkl")),
        "KNN": joblib.load(os.path.join(MODELS_DIR, "knn_smote.pkl")),
    }
    return models

models = load_assets()

# Sidebar - Model Selection
st.sidebar.header("⚙️ Model Selection")
selected_model_name = st.sidebar.selectbox("Select Model", list(models.keys()))

# Main page - Customer Data Input
st.header("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=65.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=8000.0, value=1000.0)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

with col2:
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    payment_method = st.selectbox("Payment Method", 
                                   ["Bank transfer (automatic)", 
                                    "Credit card (automatic)", 
                                    "Electronic check", 
                                    "Mailed check"])
    gender = st.selectbox("Gender", ["Male", "Female"])

with col3:
    st.write("**Services & Features**")
    senior_citizen = st.checkbox("Senior Citizen", value=False)
    partner = st.checkbox("Has Partner", value=False)
    dependents = st.checkbox("Has Dependents", value=False)
    phone_service = st.checkbox("Phone Service", value=True)
    online_security = st.checkbox("Online Security", value=False)
    online_backup = st.checkbox("Online Backup", value=False)
    device_protection = st.checkbox("Device Protection", value=False)
    tech_support = st.checkbox("Tech Support", value=False)
    streaming_tv = st.checkbox("Streaming TV", value=False)
    streaming_movies = st.checkbox("Streaming Movies", value=False)
    paperless_billing = st.checkbox("Paperless Billing", value=True)

# Construct input DataFrame with all 28 features in correct order
input_data = pd.DataFrame([{
    'gender': 1 if gender == "Female" else 0,
    'SeniorCitizen': 1 if senior_citizen else 0,
    'Partner': 1 if partner else 0,
    'Dependents': 1 if dependents else 0,
    'tenure': tenure,
    'PhoneService': 1 if phone_service else 0,
    'OnlineSecurity': 1 if online_security else 0,
    'OnlineBackup': 1 if online_backup else 0,
    'DeviceProtection': 1 if device_protection else 0,
    'TechSupport': 1 if tech_support else 0,
    'StreamingTV': 1 if streaming_tv else 0,
    'StreamingMovies': 1 if streaming_movies else 0,
    'PaperlessBilling': 1 if paperless_billing else 0,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'MultipleLines_No': 1 if multiple_lines == "No" else 0,
    'MultipleLines_No phone service': 1 if multiple_lines == "No phone service" else 0,
    'MultipleLines_Yes': 1 if multiple_lines == "Yes" else 0,
    'InternetService_DSL': 1 if internet_service == "DSL" else 0,
    'InternetService_Fiber optic': 1 if internet_service == "Fiber optic" else 0,
    'InternetService_No': 1 if internet_service == "No" else 0,
    'Contract_Month-to-month': 1 if contract == "Month-to-month" else 0,
    'Contract_One year': 1 if contract == "One year" else 0,
    'Contract_Two year': 1 if contract == "Two year" else 0,
    'PaymentMethod_Bank transfer (automatic)': 1 if payment_method == "Bank transfer (automatic)" else 0,
    'PaymentMethod_Credit card (automatic)': 1 if payment_method == "Credit card (automatic)" else 0,
    'PaymentMethod_Electronic check': 1 if payment_method == "Electronic check" else 0,
    'PaymentMethod_Mailed check': 1 if payment_method == "Mailed check" else 0,
}])

st.markdown("---")

# Prediction button
if st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True):
    
    # Load selected model
    model = models[selected_model_name]
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    # Display results
    st.subheader("📊 Prediction Result")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if probability > 0.6:
            st.error(f"⚠️ HIGH RISK\n{probability*100:.1f}%")
        elif probability > 0.4:
            st.warning(f"⚡ MEDIUM RISK\n{probability*100:.1f}%")
        else:
            st.success(f"✅ LOW RISK\n{probability*100:.1f}%")
    
    with col2:
        st.metric("Churn Probability", f"{probability*100:.1f}%")
    
    with col3:
        st.metric("Retention Probability", f"{(1-probability)*100:.1f}%")
    
    st.markdown("---")
    st.subheader("💡 Business Recommendation")
    
    if probability > 0.6:
        st.error("🚨 **IMMEDIATE ACTION** - High churn risk. Recommend aggressive retention offer.")
    elif probability > 0.4:
        st.warning("⚡ **MONITOR** - Consider proactive outreach and loyalty incentives.")
    else:
        st.success("✅ **STABLE** - Low churn risk. Continue standard service.")
    
    # Data inspection tabs
    st.markdown("---")
    st.subheader("🔍 Data Inspection")
    
    tab1, tab2 = st.tabs(["Input Data", "Feature Values"])
    
    with tab1:
        st.write("Customer data provided:")
        st.dataframe(input_data)
    
    with tab2:
        st.write("All 28 features sent to model:")
        feature_df = input_data.T
        feature_df.columns = ["Value"]
        st.dataframe(feature_df)

st.markdown("---")
st.write("**Model Info:**")
st.write(f"- Selected Model: {selected_model_name}")
st.write("- Training Method: SMOTE (balanced class training)")
st.write("- Best Model AUC: 0.836 | Recall: 64.3%")