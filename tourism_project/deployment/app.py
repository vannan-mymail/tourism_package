import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Wellness Tourism Package Predictor",
    layout="centered"
)

# 1. Load the pre-trained model pipeline
model_path = os.path.join(os.path.dirname(__file__), 'best_model.joblib')

@st.cache_resource
def load_model():
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        return None

model = load_model()

st.title("🌴 Wellness Tourism Package Purchase Predictor")
st.write("This application uses a machine learning model to predict whether a customer will purchase the newly introduced Wellness Tourism Package.")

if model is None:
    st.error(f"Model file not found at '{model_path}'. Please run the training pipeline first to save the model.")
else:
    st.subheader("Enter Customer Details")
    
    # Form for inputs to prevent continuous page reloads while typing
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=1.0, max_value=120.0, value=30.0)
            typeof_contact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
            city_tier = st.selectbox("City Tier", [1, 2, 3])
            occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
            gender = st.selectbox("Gender", ["Male", "Female"])
            num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=20, value=2)
            preferred_property_star = st.selectbox("Preferred Property Star Rating", [3.0, 4.0, 5.0])
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
            num_trips = st.number_input("Number of Trips Annually", min_value=0, max_value=50, value=3)
            
        with col2:
            passport = st.selectbox("Holds Valid Passport?", ["Yes", "No"])
            own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
            num_children_visiting = st.number_input("Number of Children Visiting (< 5 yrs)", min_value=0, max_value=10, value=0)
            designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
            monthly_income = st.number_input("Monthly Income", min_value=0.0, value=20000.0)
            pitch_satisfaction_score = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
            product_pitched = st.selectbox("Product Pitched", ["Deluxe", "Basic", "Standard", "Super Deluxe", "King"])
            num_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=20, value=3)
            duration_of_pitch = st.number_input("Duration of Pitch (Minutes)", min_value=0, max_value=120, value=15)
            
        submit_button = st.form_submit_button("Predict Purchase Likelihood")
        
    if submit_button:
        # Convert binary yes/no questions back to 1 / 0
        passport_val = 1 if passport == "Yes" else 0
        own_car_val = 1 if own_car == "Yes" else 0
        
        # Standardize female string variants to match dataset conventions if necessary
        gender_val = "Female" if gender == "Female" else "Male"
        
        # Create a dictionary matching the schema of the training set (excluding target "ProdTaken")
        input_dict = {
            'Age': age,
            'TypeofContact': typeof_contact,
            'CityTier': city_tier,
            'DurationOfPitch': duration_of_pitch,
            'Occupation': occupation,
            'Gender': gender_val,
            'NumberOfPersonVisiting': num_person_visiting,
            'NumberOfFollowups': num_followups,
            'ProductPitched': product_pitched,
            'PreferredPropertyStar': preferred_property_star,
            'MaritalStatus': marital_status,
            'NumberOfTrips': num_trips,
            'Passport': passport_val,
            'PitchSatisfactionScore': pitch_satisfaction_score,
            'OwnCar': own_car_val,
            'NumberOfChildrenVisiting': num_children_visiting,
            'Designation': designation,
            'MonthlyIncome': monthly_income
        }
        
        # Reconstruct exactly as a pandas DataFrame
        input_df = pd.DataFrame([input_dict])
        
        # Make prediction
        try:
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]
            
            st.write("---")
            if prediction == 1:
                st.success(f"🎯 **Prediction: Likely to Purchase** (Probability: {probability:.2%})")
                st.balloons()
            else:
                st.info(f"❌ **Prediction: Unlikely to Purchase** (Probability: {probability:.2%})")
        except Exception as e:
            st.error(f"An error occurred while making the prediction: {e}")
