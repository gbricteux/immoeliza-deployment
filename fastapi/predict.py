import joblib
import numpy as np
import pandas as pd

def load_models():
    '''
    Loads machine learning model, one_hot_encoder, x_scaler and y_scaler located in models folder.
    '''
    try:
        model = joblib.load('./models/xgboost_regressor.pkl')
        encoder = joblib.load('./models/one_hot_encoder.pkl')
        x_scaler = joblib.load('./models/x_scaler.pkl')
        y_scaler = joblib.load('./models/y_scaler.pkl')
        return [model, encoder, x_scaler, y_scaler]
    except FileNotFoundError:
        print("Error: models not found. Please make sure it's in the models directory.")
        return []

def preprocess(df : pd.DataFrame, encoder, x_scaler) -> np.ndarray:
    # One-hot encode categorical data
    cols_to_encode = ['transaction_type', 'property_type', 'property_subtype',
                      'property_condition', 'availability', 'province']
    cols_present = [c for c in cols_to_encode if c in df.columns]
    cols_encoded = pd.DataFrame(encoder.transform(df[cols_present]))
    df = pd.merge(df, cols_encoded, left_index = True, right_index = True)
    df = df.drop(columns = cols_present)

    X = df.drop(columns=['price'])
    X = X.to_numpy()

    # Scale numeric data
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
    return X

def predict(data : dict) -> dict:
    model, encoder, x_scaler, y_scaler = load_models()
    if model:
        # Create DataFrame from dict
        data = {
            'longitude' : [data["longitude"]],
            'latitude' : [data["latitude"]],
            'transaction_type' : ["Sale"],
            'price' : [0],
            'property_type' : [data["property_type"]],
            'property_subtype' : [data["property_subtype"]],
            'date_of_construction' : [data["date_of_construction"]],
            'property_condition' : [data["property_condition"]],
            'livable_surface' : [data["livable_surface"]],
            'number_of_bedrooms' : [data["number_of_bedrooms"]], 
            'number_of_bathrooms' : [data["number_of_bathrooms"]],
            'elevator' : [1 if data["elevator"] else 0],
            'terrace' : [data["terrace"]],
            'furnished' : [1 if data["furnished"] else 0],
            'availability' : [data["availability"]],
            'province' : [data["province"]],
            'garage' : [data["garage"]],
            'land_surface' : [data["land_surface"]],
            'energy_consumption' : [data["energy_consumption"]],
            'garden' : [data["garden"]],
            'balcony' : [1 if data["balcony"] else 0],
            'swimming_pool' : [1 if data["swimming_pool"] else 0]
        }
        df = pd.DataFrame(data)
        # Preprocess data
        X = preprocess(df, encoder, x_scaler)
        # Predict price
        y_pred = model.predict(X)
        y_pred_2d = y_pred.reshape(-1,1)
        prediction = float(y_scaler.inverse_transform(y_pred_2d)[0,0])
        return {"price":prediction, "status":200}
    else:
        return {"price":0., "status":404}
