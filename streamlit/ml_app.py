import numpy as np
import pandas as pd
import streamlit as st
import joblib

# --- Configuration ---
st.set_page_config(page_title="Immo Eliza - Price predictor", layout="centered")

# --- Data Loading and Model Training ---

def load_model():
    '''
    Loads machine learning model, one_hot_encoder, x_scaler and y_scaler located in model folder.
    '''
    try:
        model = joblib.load('./streamlit/models/xgboost_regressor.pkl')
        encoder = joblib.load('./streamlit/models/one_hot_encoder.pkl')
        x_scaler = joblib.load('./streamlit/models/x_scaler.pkl')
        y_scaler = joblib.load('./streamlit/models/y_scaler.pkl')
        return [model, encoder, x_scaler, y_scaler]
    except FileNotFoundError:
        st.error("Error: models not found. Please make sure it's in the models directory.")
        return []

model, encoder, x_scaler, y_scaler = load_model()

# Check if models was loaded successfully
if model:
    # --- Streamlit UI ---
    
    st.title(":house_with_garden: Real estate property price predictor")
    st.write("This app uses **XGBoost Regression** to predict a real estate property's **price** based on several caracteristics.")

    # --- Sidebar for Model Metrics ---
    st.sidebar.header("Model Performance")
    st.sidebar.write(f"**Model:** XGBoost Regression")
    st.sidebar.write(f"**Features (X):** Longitude, Latitude, Type, Sub-type, Date of construction, Property condition, Livable surface, Number of bedrooms, Number of bathrooms, Elevator, Terrace, Furnished, Availability, Garage, Land Surface, Energy consumption, Garden, Balcony, Swimming pool, Seller")
    st.sidebar.write(f"**Target (y):** Price (€)")
    
    # --- Input Section ---
    st.header("1. Input real estate property characteristics")
    
    # Longitude : 2.5764533 - 6.35374245
    longitude = st.number_input("Longitude (°E): ", format="%.4f", value = 4.3500, min_value = 2., max_value = 7.)
    
    # Latitude : 47.5126795 - 51.47244
    latitude = st.number_input("Latitude : (°N)", format="%.4f", value = 50.8500, min_value = 47., max_value = 52.)

    # Province : ['Brussels', 'Liège', 'Vlaams brabant', 'Namur', 'Luxembourg', 'Hainaut', 
    # 'Brabant wallon', 'Limburg', 'Oost vlaanderen', 'West vlaanderen', 'Antwerp']
    province = st.selectbox("Province :", ['Brussels', 'Liège', 'Vlaams brabant', 'Namur', 'Luxembourg', \
                                           'Hainaut', 'Brabant wallon', 'Limburg', 'Oost vlaanderen', \
                                            'West vlaanderen', 'Antwerp'], index = 0)

    # Type : ['Appartment', 'House']
    property_type = st.selectbox("Property type :", ['House', 'Appartment'], index = 0)

    # Subtype : ['Duplex', 'Flat', 'FlatStudio', 'House', 'MixedBuilding', 'GroundFloor', 'Villa',
    #            'Penthouse', 'Loft', 'Triplex', 'MasterHouse', 'Bungalow', 'Chalet', 'Cottage', 'Mansion']
    if property_type == "House":
        property_subtype = st.selectbox("Property sub type :", ['House', 'MixedBuilding', 'Villa',\
                                         'MasterHouse', 'Bungalow', 'Chalet', 'Cottage', 'Mansion'], index = 0)
    elif property_type == "Appartment":
        property_subtype = st.selectbox("Property sub type :", ['Duplex', 'Flat', 'FlatStudio', 'GroundFloor', \
                                                                'Penthouse', 'Loft', 'Triplex'], index = 0)
    else:
        property_subtype = ""

    # Date of construction : 1554 - 2028
    date_of_construction = st.number_input("Date of construction (year): ", format="%d", value = 2026, min_value = 1000)

    # Property condition : ['Excellent', 'Fully renovated', 'To be renovated', 'Normal', 'To renovate', 'Unknown', 'New', 'To restore', 'Under construction', 'To demolish']
    property_condition = st.selectbox("Property type :", ['Excellent', 'Fully renovated', 'To be renovated', \
                                                          'Normal', 'To renovate', 'Unknown', 'New', 'To restore', \
                                                          'Under construction', 'To demolish'], index = 0)

    # Livable surface : 13 - 1565
    livable_surface = st.number_input("Livable surface (m²) : ", format="%d", value = 100, min_value = 0)

    # Number of bedrooms : 0 - 26
    number_bedrooms = st.number_input("Number of bedrooms : ", format="%d", value = 3, min_value = 0)

    # Number of bathrooms : [2, 1, 3, 5, 4, 6, 7, 12, 9, 8, 10, 11, 23, 14, 22]
    number_bathrooms = st.number_input("Number of bathrooms : ", format="%d", value = 1, min_value = 0)

    # Availability : ['On contract', 'Immediately', 'Unknown', 'Negotiable', 'Soon']
    availability = st.selectbox("Availability :", ['On contract', 'Immediately', 'Unknown', 'Negotiable', \
                                                   'Soon'], index = 0)

    # Garage : [1, 4, 2, 3, 10, 5, 6]
    garage = st.number_input("Number of garages : ", format="%d", value = 0, min_value = 0)

    # Land surface : 5 - 96317
    land_surface = st.number_input("Land surface (m²) : ", format="%d", value = 150, min_value = 0)

    # Terrace : 1 - 734
    terrace = st.number_input("Terrace (m²) : ", format="%d", value = 0, min_value = 0)

    # Garden : 1 - 80000
    garden = st.number_input("Garden (m²) : ", format="%d", value = 100, min_value = 0)

    # Energy consumption : 1000 - 911959
    energy_consumption = st.number_input("Energy consumption (kWh/year) : ", format="%d", value = 10000, 
                                                                             min_value = 0)

    # Furnished : [0, 1]
    furnished = st.checkbox("Furnished :", value = False)

    # Balcony : [0, 1]
    balcony = st.checkbox("Balcony :", value = False)

    # Elevator : [0, 1]
    elevator = st.checkbox("Elevator :", value = False)

    # Swimming pool : [0, 1]
    swimming_pool = st.checkbox("Swimming pool :", value = False)

    # --- Prediction and Output ---
    st.header("2. Predicted price of property")

    # Create input list
    # ['longitude', 'latitude', 'transaction_type', 'price', 'property_type', 'property_subtype',
    #  'date_of_construction', 'property_condition', 'livable_surface', 'number_of_bedrooms', 
    #  'number_of_bathrooms', 'elevator', 'terrace', 'furnished', 'availability', 'province',
    #  'garage', 'land_surface', 'energy_consumption', 'garden', 'balcony', 'swimming_pool']
    data = {
        'longitude' : [longitude],
        'latitude' : [latitude],
        'transaction_type' : ["Sale"],
        'price' : [0],
        'property_type' : [property_type],
        'property_subtype' : [property_subtype],
        'date_of_construction' : [date_of_construction],
        'property_condition' : [property_condition],
        'livable_surface' : [livable_surface],
        'number_of_bedrooms' : [number_bedrooms], 
        'number_of_bathrooms' : [number_bathrooms],
        'elevator' : [1 if elevator else 0],
        'terrace' : [terrace],
        'furnished' : [1 if furnished else 0],
        'availability' : [availability],
        'province' : [province],
        'garage' : [garage],
        'land_surface' : [land_surface],
        'energy_consumption' : [energy_consumption],
        'garden' : [garden],
        'balcony' : [1 if balcony else 0],
        'swimming_pool' : [1 if swimming_pool else 0]
    }
    df = pd.DataFrame(data)

    # One-hot encode categorical data
    cols_to_encode = ['transaction_type', 'property_type', 'property_subtype',
                      'property_condition', 'availability', 'province']
    cols_present = [c for c in cols_to_encode if c in df.columns]
    cols_encoded = pd.DataFrame(encoder.transform(df[cols_present]))
    df = pd.merge(df, cols_encoded, left_index = True, right_index = True)
    df = df.drop(columns = cols_present)

    X = df.drop(columns=['price'])
    X = X.to_numpy()

    # Scale numeric data : ['longitude', 'latitude', 'date_of_construction', 'livable_surface', 
    #                       'number_of_bedrooms', 'number_of_bathrooms', 'terrace', 'garage',
    #                       'land_surface', 'energy_consumption', 'garden']
    cols_to_scale = ['longitude', 'latitude', 'date_of_construction', 'livable_surface',
                     'number_of_bedrooms', 'number_of_bathrooms', 'terrace', 'garage',
                     'land_surface', 'energy_consumption', 'garden']
    X = X.astype(np.float64, copy = False)
    cols_present = [c for c in cols_to_scale if c in df.columns]
    array_cols = []
    for col in cols_present:
        if col in df.columns:
            array_cols.append(df.columns.get_loc(col))
    X_sub = X[:,array_cols]
    X[:,array_cols] = x_scaler.transform(X_sub)

    # Make the prediction
    y_pred = model.predict(X)
    y_pred_2d = y_pred.reshape(-1,1)
    prediction = int(y_scaler.inverse_transform(y_pred_2d)[0,0])

    st.success(f"Based on input characteristics, the predicted price of the property is:")
    st.markdown(f"## {prediction:,} €")
