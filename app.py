import streamlit as st #streamlit run MajorProject/app.py
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
import numpy as np
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Churn Prediction | Customer Dashboard", layout="wide")

#CSS
st.markdown("""
<style>
    /* Sleek Professional Theme */
    .kpi-card {
        background-color: #ffffff;
        padding: 24px; 
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .kpi-value { font-size: 2.2rem; font-weight: 700; color: #0f172a; }
    .kpi-label { font-size: 0.85rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;}
    .insight-box {
        background-color: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 16px;
        border-radius: 6px;
        margin-bottom: 12px;
        color: #334155;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
    }
    @media (prefers-color-scheme: dark) {
        .kpi-card {
            background-color: #1e293b; 
            border: 1px solid #334155;
            box-shadow: 0 4px 6px rgba(0,0,0,0.2);
        }
        .kpi-value { color: #f8fafc; }
        .kpi-label { color: #94a3b8; }
        .insight-box {
            background-color: #0f172a;
            color: #e2e8f0;
            border: 1px solid #334155;
            border-left: 4px solid #3b82f6;
        }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    try:
        model = joblib.load('final_xgboost_model.pkl')
        le = joblib.load('final_label_encoder.pkl')
        return model, le
    except:
        st.error("Model files not found. Please run churn_model.py first.")
        return None, None

model, le = load_models()

@st.cache_resource
def get_db_connection():
    try:
        db_url = os.getenv('DB_CONNECTION_STRING')
        engine = create_engine(db_url)
        return engine
    except Exception as e:
        return None

engine = get_db_connection()


def generate_insights(shap_values, feature_names, churn_prob):
    if churn_prob < 0.40:
        return ["Strategy: Customer profile is stable. Continue standard engagement programs."]
        
    insights = []
    shap_df = pd.DataFrame({'feature': feature_names, 'shap_value': shap_values})
    top_drivers = shap_df[shap_df['shap_value'] > 0].sort_values(by='shap_value', ascending=False)
    
    for _, row in top_drivers.head(3).iterrows():
        feat = row['feature']
        if feat == 'MonthlyCharges':
            insights.append("Action Required: High Monthly Charges driving risk. Target with a personalized 15% discount for 3 months.")
        elif feat == 'Contract':
            insights.append("Action Required: Monthly contract structure is a risk factor. Propose a 1-Year Contract upgrade with promotional pricing.")
        elif feat == 'TechSupport':
            insights.append("Action Required: Lack of Tech Support identified. Offer a 3-month complimentary premium support trial.")
        elif feat == 'InternetService':
            insights.append("Action Required: Network service type correlation detected. Schedule a proactive customer success check-in.")
        elif 'Streaming' in feat:
            insights.append(f"Action Required: Usage patterns in {feat} impact retention. Suggest bundling streaming with internet services.")
        elif feat == 'tenure':
            insights.append("Action Required: Early lifecycle attrition risk. Assign onboarding specialist to improve initial retention.")
        elif feat == 'PaymentMethod':
            insights.append("Action Required: Manual payment method correlated with risk. Incentivize transition to auto-pay with a credit.")
        
    if not insights:
        insights.append("Strategy: Maintain baseline standard engagement and monitor portfolio risk.")
    return insights

def get_feature_val_str(feature, val):
    if feature in ['gender']:
        return "Male" if val == 1 else "Female"
    elif feature in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'SeniorCitizen']:
        return "Yes" if val == 1 else "No"
    elif feature == 'InternetService':
        return "Fiber optic" if val == 1 else ("No" if val == 2 else "DSL")
    elif feature == 'Contract':
         return "One year" if val == 1 else ("Two year" if val == 2 else "Month-to-month")
    elif feature == 'PaymentMethod':
         return "Mailed check" if val == 1 else ("Bank transfer" if val == 2 else ("Credit card" if val == 3 else "Electronic check"))
    else:
        return str(val)


st.title("Modelling and Development of an Intelligent Customer Churn Prediction and Strategic Retention System for Telecom")
st.write("Welcome to customer retention dashboard. Predict churn, analyze risk factors, and get AI-powered strategies to keep the customers.")

#Gemini API
gemini_api_key = os.getenv("GEMINI_API_KEY")
if gemini_api_key:
    genai.configure(api_key=gemini_api_key)

page = st.radio("Navigation", ["Global Dashboard", "Customer 360", "What-If Simulator"], horizontal=True, label_visibility="collapsed")

#DASHBOARD
if page == "Global Dashboard":
    st.header("Global Overview")
    if engine:
        try:
            df_dash = pd.read_sql('SELECT * FROM final_strategic_retention_dashboard', engine)
            contract_map = {0: 'Month-to-month', 1: 'One year', 2: 'Two year'}
            if 'Contract' in df_dash.columns:
                df_dash['Contract'] = df_dash['Contract'].map(contract_map).fillna(df_dash['Contract'])
            
            col1, col2, col3, col4 = st.columns(4)
            total_customers = len(df_dash)
            high_risk = len(df_dash[df_dash['Churn_Probability'] >= 0.8])
            rev_at_risk = df_dash[df_dash['Churn_Probability'] >= 0.8]['MonthlyCharges'].sum()
            avg_churn = df_dash['Churn_Probability'].mean() * 100
            
            with col1:
                st.markdown(f'<div class="kpi-card"><div class="kpi-value">{total_customers:,}</div><div class="kpi-label">Total Customers</div></div>', unsafe_allow_html=True)
            with col2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color: #ef4444;">{high_risk:,}</div><div class="kpi-label">High Risk Customers</div></div>', unsafe_allow_html=True)
            with col3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color: #f59e0b;">${rev_at_risk:,.2f}</div><div class="kpi-label">Monthly Revenue at Risk</div></div>', unsafe_allow_html=True)
            with col4:
                st.markdown(f'<div class="kpi-card"><div class="kpi-value" style="color: #10b981;">{avg_churn:.1f}%</div><div class="kpi-label">Avg Portfolio Risk</div></div>', unsafe_allow_html=True)
            
            st.divider()
            
            st.subheader("High Risk Customers Action List")
            st.dataframe(
                df_dash[df_dash['Churn_Probability'] >= 0.8][['customerID', 'Churn_Probability', 'Retention_Strategy', 'MonthlyCharges', 'Contract']].sort_values(by='Churn_Probability', ascending=False).head(50), 
                use_container_width=True
            )
            
        except Exception as e:
            st.error(f"Could not load dashboard data from PostgreSQL: {e}")
            st.info("Make sure you have run the `churn_model.py` script to populate the Database.")
    else:
        st.warning("Database Connection Failed. Please check PostgreSQL status.")

#CUSTOMER 360
elif page == "Customer 360":
    st.header("Customer Search & Analysis")
    st.write("Search the database for a specific customer to see their metrics and get an AI Action Plan.")
    if engine:
        try:
            df_search = pd.read_sql('SELECT * FROM final_strategic_retention_dashboard', engine)
            
            df_search = df_search.sort_values(by='customerID').reset_index(drop=True)
            cust_list = df_search['customerID'].tolist()
            
            search_id = st.selectbox("Search Customer ID", ["-- Select a Customer --"] + cust_list, key="customer_search_box")
            
            if search_id != "-- Select a Customer --":
                cust_data = df_search[df_search['customerID'] == search_id].iloc[0]
                
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.subheader("Customer Profile")
                    

                    contract_val = cust_data['Contract']
                    contract_display = {0: 'Month-to-month', 1: 'One year', 2: 'Two year'}.get(contract_val, contract_val)

                    st.info(f"**Tenure:** {cust_data['tenure']} months\n\n**Contract:** {contract_display}\n\n**Monthly Cost:** ${cust_data['MonthlyCharges']:.2f}")
                    st.metric("Churn Probability", f"{cust_data['Churn_Probability']:.2%}")
                    val_category = "High Value" if cust_data['MonthlyCharges'] > 65 else "Low Value"
                    risk_category = "High Risk" if cust_data['Churn_Probability'] > 0.5 else "Low Risk"
                        
                    category_placeholder = st.empty()
                    category_placeholder.success(f"**Customer Category:** {val_category}, {risk_category}")
                
                with c2:
                    st.subheader("AI Insight Engine")
                    
                    cols_to_drop = ['customerID', 'Churn', 'Churn_Probability', 'Retention_Strategy']
                    feature_cols = [c for c in df_search.columns if c not in cols_to_drop]
                    input_vector = df_search[df_search['customerID'] == search_id][feature_cols]
                    
                    # Generate SHAP
                    def model_predict(data):
                        return model.predict_proba(data)
                    
                    background = df_search[feature_cols].mean().to_frame().T
                    explainer = shap.Explainer(model_predict, background)
                    shap_values = explainer(input_vector)
                    
                    st.markdown("### AI Generation Engine")
                    
                    if st.button("Generate AI Strategy", type="primary", use_container_width=True):
                        if gemini_api_key:
                            with st.spinner("Gemini is analyzing data and computing the optimal strategy..."):
                                try:
                                    shap_df = pd.DataFrame({'Feature': feature_cols, 'Impact': shap_values[0,:,1].values})
                                    # Get top 3 factors increasing risk and top 3 factors reducing risk
                                    top_risk_drivers = shap_df[shap_df['Impact'] > 0].sort_values(by='Impact', ascending=False).head(3)
                                    top_retention_drivers = shap_df[shap_df['Impact'] < 0].sort_values(by='Impact', ascending=True).head(3)

                                    risk_str = ", ".join([f"{row['Feature']}={get_feature_val_str(row['Feature'], input_vector.iloc[0, feature_cols.index(row['Feature'])])} (+{row['Impact']:.2%})" for _, row in top_risk_drivers.iterrows()])
                                    retention_str = ", ".join([f"{row['Feature']}={get_feature_val_str(row['Feature'], input_vector.iloc[0, feature_cols.index(row['Feature'])])} ({row['Impact']:.2%})" for _, row in top_retention_drivers.iterrows()])
                                    
                                    prompt = f"""You are an Expert Enterprise Customer Retention Specialist.
Analyze this customer's data and explain the factors driving their churn probability before providing a targeted retention strategy.

Customer Profile:
- Tenure: {cust_data['tenure']} months
- Monthly Charges: ${cust_data['MonthlyCharges']:.2f}
- Contract Type: {contract_display}

Churn Probability: {cust_data['Churn_Probability']:.2%}
Factors Increasing Churn Risk: {risk_str}
Factors Decreasing Churn Risk: {retention_str}

Output these EXACTLY 3 sections. Do not use huge markdown headers (like ###). Use bolding and concise bullet points. Maximum 2 short sentences per section.
1. Churn Drivers Analysis (Explain WHY the specific factors are reducing or increasing churn rate).
2. Worth Sustaining? (LTV & Priority Analysis).
3. Recommended Action & Pitch (Specific discount/trial and a 1-liner pitch scenario).
"""
                                    model_g = genai.GenerativeModel('gemini-2.5-flash')
                                    response = model_g.generate_content(prompt)

                                    st.markdown(f'<div style="background-color: #f8fafc; border-left: 4px solid #8b5cf6; padding: 16px; border-radius: 6px; margin-bottom: 12px; border: 1px solid #e2e8f0; color: #334155;">{response.text}</div>', unsafe_allow_html=True)
                                except Exception as e:
                                    st.error(f"Error communicating with Gemini: {e}")
                        else:
                            st.error("Please add your GEMINI_API_KEY to the .env file first!")
                    
                    st.markdown("### SHAP Waterfall Explanation")
                    import copy
                    shap_val_plot = copy.deepcopy(shap_values[0, :, 1])
                    display_data = []
                    for i, feature in enumerate(feature_cols):
                        val = input_vector.iloc[0, i]
                        display_data.append(get_feature_val_str(feature, val))
                    shap_val_plot.data = np.array(display_data)

                    fig, ax = plt.subplots(figsize=(6, 4))
                    shap.plots.waterfall(shap_val_plot, max_display=10, show=False)
                    st.pyplot(fig)
        except Exception as e:
            st.error(f"Error fetching customer: {e}")
    else:
        st.warning("Database Connection Failed. Please check PostgreSQL status.")


#SIMULATOR
elif page == "What-If Simulator":
    st.header("What-If Scenario Simulator")
    st.write("Modify properties to see how they impact a generic customer's likelihood to churn in real-time.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        
        st.subheader("Billing")
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

    with col2:
        st.subheader("Account")
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        m_charges = st.number_input("Monthly Charges ($)", 0.0, 500.0, 70.0)
        t_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 840.0)

    with col3:
        st.subheader("Services")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        
    if st.button("Simulate Scenario"):
        inputs = {
            'gender': gender, 'SeniorCitizen': senior, 'Partner': partner, 
            'Dependents': dependents, 'tenure': tenure, 'PhoneService': phone,
            'MultipleLines': multiple, 'InternetService': internet, 
            'OnlineSecurity': security, 'OnlineBackup': backup, 
            'DeviceProtection': protection, 'TechSupport': support, 
            'StreamingTV': tv, 'StreamingMovies': movies, 
            'Contract': contract, 'PaperlessBilling': paperless, 
            'PaymentMethod': payment, 'MonthlyCharges': m_charges, 
            'TotalCharges': t_charges
        }
        
        input_df = pd.DataFrame([inputs])
        
        binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0}
        service_map = {'DSL': 0, 'Fiber optic': 1, 'No': 2}
        contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        
        input_df['gender'] = input_df['gender'].map(binary_map)
        input_df['Partner'] = input_df['Partner'].map(binary_map)
        input_df['Dependents'] = input_df['Dependents'].map(binary_map)
        input_df['PhoneService'] = input_df['PhoneService'].map(binary_map)
        input_df['PaperlessBilling'] = input_df['PaperlessBilling'].map(binary_map)
        input_df['InternetService'] = input_df['InternetService'].map(service_map)
        input_df['Contract'] = input_df['Contract'].map(contract_map)
        
        cols_to_fix = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
                       'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
        for col in cols_to_fix:
            input_df[col] = input_df[col].apply(lambda x: 1 if x == 'Yes' else 0)
            
        payment_map = {"Electronic check": 0, "Mailed check": 1, "Bank transfer": 2, "Credit card": 3}
        input_df['PaymentMethod'] = input_df['PaymentMethod'].map(payment_map)
        
        prob = model.predict_proba(input_df)[0][1]
        
        b1, b2 = st.columns([1, 2])
        with b1:
            st.metric("Simulated Risk Score", f"{prob:.2%}")
            if prob > 0.7: st.error("High Risk")
            elif prob > 0.4: st.warning("Medium Risk")
            else: st.success("Low Risk")
            
        with b2:
            st.markdown("### AI Generation Engine")
            def model_predict(data):
                return model.predict_proba(data)
            
            background_df = pd.read_sql('SELECT * FROM final_strategic_retention_dashboard', engine)[input_df.columns]
            background = background_df.mean().to_frame().T
            explainer = shap.Explainer(model_predict, background)
            shap_values = explainer(input_df)
            
            if gemini_api_key:
                with st.spinner("Gemini is analyzing simulated data..."):
                    try:
                        shap_df = pd.DataFrame({'Feature': input_df.columns, 'Impact': shap_values[0,:,1].values})
                        top_risk_drivers = shap_df[shap_df['Impact'] > 0].sort_values(by='Impact', ascending=False).head(3)
                        top_retention_drivers = shap_df[shap_df['Impact'] < 0].sort_values(by='Impact', ascending=True).head(3)

                        risk_str = ", ".join([f"{row['Feature']}={get_feature_val_str(row['Feature'], input_df.iloc[0][row['Feature']])} (+{row['Impact']:.2%})" for _, row in top_risk_drivers.iterrows()])
                        retention_str = ", ".join([f"{row['Feature']}={get_feature_val_str(row['Feature'], input_df.iloc[0][row['Feature']])} ({row['Impact']:.2%})" for _, row in top_retention_drivers.iterrows()])

                        prompt = f"""You are an Expert Enterprise Customer Retention Specialist.
Analyze this simulated customer data and explain the factors driving their churn probability before providing a targeted retention strategy.

Customer Profile:
- Tenure: {tenure} months
- Monthly Charges: ${m_charges:.2f}
- Contract Type: {contract}

Simulated Churn Probability: {prob:.2%}
Factors Increasing Churn Risk: {risk_str}
Factors Decreasing Churn Risk: {retention_str}

Output these EXACTLY 3 sections. Do not use huge markdown headers (like ###). Use bolding and concise bullet points. Maximum 2 short sentences per section.
1. Churn Drivers Analysis (Explain WHY the specific factors are reducing or increasing churn rate).
2. Worth Sustaining? (LTV & Priority Analysis).
3. Recommended Action & Pitch (Specific discount/trial and a 1-liner pitch scenario).
"""
                        model_g = genai.GenerativeModel('gemini-2.5-flash')
                        response = model_g.generate_content(prompt)
                        st.markdown(f'<div style="background-color: #f8fafc; border-left: 4px solid #8b5cf6; padding: 16px; border-radius: 6px; margin-bottom: 12px; border: 1px solid #e2e8f0; color: #334155;">{response.text}</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error communicating with Gemini: {e}")
            else:
                sim_insights = generate_insights(shap_values[0,:,1].values, input_df.columns, prob)
                for action in sim_insights:
                    st.markdown(f'<div class="insight-box">{action}</div>', unsafe_allow_html=True)
