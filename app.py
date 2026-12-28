import streamlit as st
import pandas as pd
import joblib
heart_model = joblib.load(
    "models/heart_disease_model.pkl"
)

diabetes_model = joblib.load(
    "models/diabetes_model.pkl"
)
st.set_page_config(
    page_title="Health Risk Predictor",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Early-Stage Health Risk Predictor")

st.write(
    "Explore heart disease and diabetes risk predictions "
    "using machine learning."
)
option = st.sidebar.selectbox(
    "Choose Prediction",
    [
        "Home",
        "Heart Disease Prediction",
        "Diabetes Risk Prediction"
    ]
)

st.write("Selected:", option)
if option == "Home":

    st.title("🩺 Early-Stage Health Risk Predictor")

    st.markdown(
        """
        ### Welcome to our Machine Learning Health Prediction System

        This application uses Machine Learning models to explore
        predicted patterns associated with two health conditions.
        """
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("❤️ Heart Disease")
        st.write(
            "Explore a model prediction using selected "
            "health-related input features."
        )

    with col2:
        st.subheader("🩸 Diabetes")
        st.write(
            "Explore a model prediction using selected "
            "symptoms and demographic input features."
        )

    st.divider()

   # st.subheader("🤖 Machine Learning Algorithms")

    # st.markdown("""
    # - Logistic Regression
    # - Random Forest
    # - Support Vector Machine (SVM)
    # """)

    st.info(
        "Educational project only. Predictions are not medical "
        "diagnoses and should not guide treatment decisions."
    )
if option == "Heart Disease Prediction":

    st.header("❤️ Heart Disease Risk Prediction")
    st.write("Enter your health details below.")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Personal Details")

        age = st.number_input(
            "Age", min_value=1, max_value=120, value=45
        )

        gender = st.selectbox("Gender", ["Male", "Female"])
        gender_value = 1 if gender == "Male" else 0

        resting_bp = st.number_input(
            "Resting Blood Pressure",
            min_value=50, max_value=250, value=120
        )

        cholesterol = st.number_input(
            "Cholesterol Level",
            min_value=50, max_value=600, value=200
        )

        max_heart_rate = st.number_input(
            "Maximum Heart Rate",
            min_value=50, max_value=250, value=150
        )

        fasting_sugar = st.selectbox(
            "Fasting Blood Sugar", [0, 1]
        )

        ecg = st.selectbox("ECG Result", [0, 1, 2])

    with col2:

        st.subheader("Heart Examination Details")

        chest_pain = st.selectbox(
            "Chest Pain Type", [1, 2, 3, 4]
        )

        exercise_angina = st.selectbox(
            "Exercise Induced Angina", [0, 1]
        )

        st_depression = st.number_input(
            "ST Depression",
            min_value=0.0, max_value=10.0, value=1.0
        )

        st_slope = st.selectbox(
            "ST Slope", [1, 2, 3]
        )

        major_vessels = st.selectbox(
            "Number of Major Vessels", [0, 1, 2, 3]
        )

        thalassemia = st.selectbox(
            "Thalassemia Type", [3, 6, 7]
        )

    input_data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender_value],
        "Chest_Pain_Type": [chest_pain],
        "Resting_Blood_Pressure": [resting_bp],
        "Cholesterol_Level": [cholesterol],
        "Fasting_Blood_Sugar": [fasting_sugar],
        "ECG_Result": [ecg],
        "Maximum_Heart_Rate": [max_heart_rate],
        "Exercise_Induced_Angina": [exercise_angina],
        "ST_Depression": [st_depression],
        "ST_Slope": [st_slope],
        "Major_Vessels": [major_vessels],
        "Thalassemia_Type": [thalassemia]
    })

    st.divider()

    if st.button("Predict Heart Disease Risk"):

        prediction = heart_model.predict(input_data)[0]

        probability = heart_model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Higher predicted likelihood of heart disease")
        else:
            st.success("Lower predicted likelihood of heart disease")

        st.write(f"Model predicted probability: {probability:.2%}")

        st.warning(
            "This is an educational ML prediction, not a medical diagnosis."
        )
       

elif option == "Diabetes Risk Prediction":

    st.header("🩸 Diabetes Risk Prediction")
    st.write("Enter your health details below.")

    # Create two columns
    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Personal Details")

        age = st.number_input(
            "Age", min_value=1, max_value=120, value=30
        )

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        st.subheader("Symptoms")

        frequent_urination = st.selectbox(
            "Frequent Urination", ["No", "Yes"]
        )

        excessive_thirst = st.selectbox(
            "Excessive Thirst", ["No", "Yes"]
        )

        sudden_weight_loss = st.selectbox(
            "Sudden Weight Loss", ["No", "Yes"]
        )

        weakness = st.selectbox(
            "Weakness", ["No", "Yes"]
        )

        excessive_hunger = st.selectbox(
            "Excessive Hunger", ["No", "Yes"]
        )

        genital_thrush = st.selectbox(
            "Genital Thrush", ["No", "Yes"]
        )

    with col2:

        st.subheader("Additional Symptoms")

        blurred_vision = st.selectbox(
            "Blurred Vision", ["No", "Yes"]
        )

        itching = st.selectbox(
            "Itching", ["No", "Yes"]
        )

        irritability = st.selectbox(
            "Irritability", ["No", "Yes"]
        )

        delayed_healing = st.selectbox(
            "Delayed Healing", ["No", "Yes"]
        )

        partial_muscle_weakness = st.selectbox(
            "Partial Muscle Weakness", ["No", "Yes"]
        )

        muscle_stiffness = st.selectbox(
            "Muscle Stiffness", ["No", "Yes"]
        )

        hair_loss = st.selectbox(
            "Hair Loss", ["No", "Yes"]
        )

        obesity = st.selectbox(
            "Obesity", ["No", "Yes"]
        )

    st.divider()

    if st.button("Predict Diabetes Risk"):

        input_data = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Frequent_Urination": frequent_urination,
            "Excessive_Thirst": excessive_thirst,
            "Sudden_Weight_Loss": sudden_weight_loss,
            "Weakness": weakness,
            "Excessive_Hunger": excessive_hunger,
            "Genital_Thrush": genital_thrush,
            "Blurred_Vision": blurred_vision,
            "Itching": itching,
            "Irritability": irritability,
            "Delayed_Healing": delayed_healing,
            "Partial_Muscle_Weakness": partial_muscle_weakness,
            "Muscle_Stiffness": muscle_stiffness,
            "Hair_Loss": hair_loss,
            "Obesity": obesity
        }])

        prediction = diabetes_model.predict(input_data)[0]

        probability = diabetes_model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Model predicts: Diabetes Positive")
        else:
            st.success("Model predicts: Diabetes Negative")

        st.write(
            f"Model predicted probability: {probability * 100:.2f}%"
        )

        st.warning(
            "This is an educational ML prediction, not a medical diagnosis."
        )


    
