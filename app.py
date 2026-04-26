
#  last working code  of app.py


import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

# -------------------------------
# Background Image
# -------------------------------

def get_base64_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def set_background(image_path):
    img_base64 = get_base64_image(image_path)
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{img_base64}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}

        /* Dark overlay so text remains readable */
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background: rgba(0, 0, 0, 0.55);
            z-index: 0;
        }}

        /* Ensure all content sits above overlay */
        .stApp > * {{
            position: relative;
            z-index: 1;
        }}

        /* White text throughout */
        h1, h2, h3, h4, h5, h6,
        .stMarkdown, .stText, label,
        .stSelectbox label, .stNumberInput label,
        .stTextInput label, p {{
            color: #FFFFFF !important;
        }}

        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {{
            background-color: rgba(0, 0, 0, 0.4);
            border-radius: 10px;
            padding: 4px;
        }}

        .stTabs [data-baseweb="tab"] {{
            color: #FFFFFF !important;
            font-weight: 600;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: rgba(255, 255, 255, 0.2) !important;
            border-radius: 8px;
        }}

        /* Input fields */
        .stSelectbox div[data-baseweb="select"] > div,
        .stTextInput input,
        .stNumberInput input {{
            background-color: rgba(255, 255, 255, 0.15) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255, 255, 255, 0.3) !important;
            border-radius: 8px;
        }}

        /* Predict button */
        .stButton > button {{
            background-color: #2D6A4F;
            color: #FFFFFF;
            font-weight: 700;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 2rem;
            transition: background-color 0.2s;
        }}

        .stButton > button:hover {{
            background-color: #52B788;
            color: #FFFFFF;
        }}

        /* Dataframe */
        .stDataFrame {{
            background-color: rgba(0, 0, 0, 0.4) !important;
            border-radius: 10px;
        }}

        /* Success box */
        .stSuccess {{
            background-color: rgba(45, 106, 79, 0.7) !important;
            border-radius: 8px;
            color: #FFFFFF !important;
        }}

        /* Subheader */
        .stSubheader {{
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Apply background — make sure back-img.jpg is in the same folder as app.py
set_background("image/back-img.jpg")


# -------------------------------
# Tabs
# -------------------------------

tab1, tab2 = st.tabs([
    "💰 Profit Based Recommendation",
    "🌱 Soil Based Recommendation"
])


# -------------------------------
# Load trained models
# -------------------------------

yield_model   = joblib.load("models/yield_model.pkl")
le_state      = joblib.load("models/state_encoder.pkl")
le_crop       = joblib.load("models/crop_encoder.pkl")
le_season     = joblib.load("models/season_encoder.pkl")
le_Dist     = joblib.load("models/Dist_encoder.pkl")
price_model = joblib.load("models/price_model.pkl")

# Load soil model
soil_model           = joblib.load("models/soil_model.pkl")
soil_state_encoder   = joblib.load("models/soil_state_encoder.pkl")
soil_type_encoder    = joblib.load("models/soil_encoder.pkl")
soil_crop_encoder    = joblib.load("models/soil_crop_encoder.pkl")
soil_confusable_vegs = joblib.load("models/soil_confusable_vegs.pkl")
soil_scaler          = joblib.load("models/soil_scaler.pkl")

CONFIDENCE_THRESHOLD = 0.40

# Load cost dataset
cost_df = pd.read_csv("data/crop_cost.csv")
crop_cost = dict(zip(cost_df["Crop"], cost_df["Cost"]))

price_df = pd.read_csv("data/crop_price_avg.csv")
crop_avg_price = dict(zip(price_df["Crop"], price_df["Price"]))




# -------------------------------
# Tab 1 — Profit Based Recommendation
# -------------------------------

with tab1:
    st.title("AI-Based Crop Recommendation System")
    st.write("Predict the most profitable crop")
    default_state = "Odisha"
    default_dist = "KORAPUT"
    

    state       = st.selectbox("Select State", le_state.classes_ , index=list(le_state.classes_).index(default_state))
    season      = st.selectbox("Select Season", le_season.classes_)
    Dist      = st.selectbox("Select Dist", le_Dist.classes_ ,index=list(le_Dist.classes_).index(default_dist))
    # district    = st.text_input("Type District")
    area        = st.number_input("Area (hectares)", min_value=1.0)
    year        = st.number_input("Year", min_value=2000, max_value=2035, value=2026)
    temperature = st.number_input("Temperature (°C)")
    rainfall    = st.number_input("Rainfall (mm)")

    if st.button("Predict Best Crop"):

        state_encoded  = le_state.transform([state])[0]
        season_encoded = le_season.transform([season])[0]
        Dist_encoded = le_Dist.transform([Dist])[0]

        candidate_crops = list(le_crop.classes_)
        results = []

        for crop in candidate_crops:

            crop_encoded = le_crop.transform([crop])[0]

            yield_input = pd.DataFrame([{
                "State":       state_encoded,
                "District_Name":Dist_encoded,
                "Crop":        crop_encoded,
                "Season":      season_encoded,
                "Area":        area,
                "Rainfall":    rainfall,
                "Temperature": temperature
            }])

            yield_log       = yield_model.predict(yield_input)
            predicted_yield = max(0.1, np.expm1(yield_log)[0])
            
            price_input = pd.DataFrame([{
                "Year": year,
                "Month": 6,
                "State": state_encoded,
                "Crop": crop_encoded,
                "Temperature (Celsis)": temperature,
                "Rainfall in mm": rainfall  
            }])
            
            price_log = price_model.predict(price_input)
            model_price = max(1, np.expm1(price_log)[0])
            dataset_price = crop_avg_price.get(crop, model_price)
            predicted_price = (model_price * 0.7) + (dataset_price * 0.3)

            default_cost = cost_df["Cost"].mean()
            cost = crop_cost.get(crop, default_cost)
            cost = cost * area
            profit_per_hectare = ((predicted_yield * 10) * predicted_price) - cost
            profit = (profit_per_hectare * area) / 100000

            results.append({
                "Crop": crop,
                "Predicted Yield [metric tones/hec] ": predicted_yield,
                "Predicted Price [(₹)/Q] ": predicted_price,
                "Cost/hec [(₹)]": cost,
                "Expected Profit (₹ Lakh)": round(profit, 2)
            })

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values(by="Expected Profit (₹ Lakh)", ascending=False)

        st.subheader("Crop Profit Prediction")
        st.dataframe(results_df)

        best_crop = results_df.iloc[0]["Crop"]
        st.success(f"Recommended Crop: {best_crop}")
        
        import matplotlib.pyplot as plt
        top10_df = results_df.head(10)
        fig, ax = plt.subplots()
        ax.bar(top10_df["Crop"], top10_df["Expected Profit (₹ Lakh)"])
        ax.set_ylabel("Profit (₹ Lakh)")
        ax.set_title("Top 10 Most Profitable Crops")
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
# ----------------------------------------------
# Soil Based Crop Recommendation
# ----------------------------------------------
with tab2:
    st.title("Soil Based Crop Recommendation")

    soil_state = st.selectbox(
        "Select State",
        soil_state_encoder.classes_,
        key="soil_state"
    )

    soil_type = st.selectbox(
        "Select Soil Type",
        soil_type_encoder.classes_
    )

    n           = st.number_input("Nitrogen (N)",      min_value=0.0, key="soil_n")
    p           = st.number_input("Phosphorus (P)",    min_value=0.0, key="soil_p")
    k           = st.number_input("Potassium (K)",     min_value=0.0, key="soil_k")
    temperature = st.number_input("Temperature (°C)",  min_value=0.0, key="soil_temp")
    humidity    = st.number_input("Humidity (%)",      min_value=0.0, key="soil_hum")
    ph          = st.number_input("pH Value",          min_value=0.0, key="soil_ph")
    rainfall    = st.number_input("Rainfall (mm)",     min_value=0.0, key="soil_rain")
    crop_price  = st.number_input(
        "Expected Crop Price (₹/Quintal)",
        min_value=0.0,
        value=1500.0,
        help="Enter the average market price you expect for crops in your region"
    )

    if st.button("Recommend Crops (Soil Model)"):

        state_encoded = soil_state_encoder.transform([soil_state])[0]
        soil_encoded  = soil_type_encoder.transform([soil_type])[0]

        n_p_ratio  = n / (p + 1)
        n_k_ratio  = n / (k + 1)
        p_k_ratio  = p / (k + 1)
        npk_total  = n + p + k
        temp_humid = temperature * humidity / 100
        rain_humid = rainfall    * humidity / 100

        input_data = np.array([[
            state_encoded, soil_encoded,
            n, p, k,
            temperature, humidity, ph, rainfall,
            crop_price,
            n_p_ratio, n_k_ratio, p_k_ratio,
            npk_total, temp_humid, rain_humid
        ]])

        input_scaled = soil_scaler.transform(input_data)
        probs        = soil_model.predict_proba(input_scaled)[0]

        top_crop = soil_crop_encoder.classes_[np.argmax(probs)]
        top_conf = probs[np.argmax(probs)]

        if top_conf < 0.40 and top_crop in soil_confusable_vegs:
            # st.warning("⚠ Similar growing conditions detected for multiple crops.")
            st.write("All of the following vegetables grow well in these conditions:")
            cluster = []
            for veg in sorted(soil_confusable_vegs):
                if veg in soil_crop_encoder.classes_:
                    idx = np.where(soil_crop_encoder.classes_ == veg)[0][0]
                    cluster.append((veg, probs[idx]))
            cluster.sort(key=lambda x: -x[1])
            for i, (veg, conf) in enumerate(cluster, 1):
                st.write(f"{i}. **{veg}**  —  score: {conf*100:.1f}%")
        else:
            st.success("✅ Top Suitable Crops Based on Soil")
            for i, idx in enumerate(np.argsort(probs)[::-1][:5], 1):
                st.write(f"{i}. **{soil_crop_encoder.classes_[idx]}**  —  {probs[idx]*100:.1f}%")
        
        
        
        
        
        
        
        
        






































