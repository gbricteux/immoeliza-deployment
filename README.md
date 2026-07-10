# Immo Eliza Deployment


## 🏢 Description

This project aims to deploy a machine learning model that predicts the price of a real estate property in Belgium, based on several features.  

This is the fourth part of the Immo Eliza project for which we first scraped the Immo Vlan properties ([immoeliza-scraping](https://github.com/gbricteux/immoeliza-scraping)), then analyzed and cleaned the data ([immoeliza-data-analysis](https://github.com/gbricteux/immoeliza-data-analysis)) and then developed machine learning models that predict the price of real estate properties based on several features ([immoeliza-ml](https://github.com/gbricteux/immoeliza-ml)).  

The project provides two deployment options. The first option is to use **Streamlit** to deploy a user interface. The second option is to use **FastAPI** to create an online API.  

## 📦 Repo structure

```
.
├── fastapi/
│   ├── app.py
│   └── predict.py
├── models/
│   ├── one_hot_encoder.pkl
│   ├── x_scaler.pkl
│   ├── xgboost_regressor.pkl
│   └── y_scaler.pkl
├── streamlit/
│   └── ml_app.py
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## 🛎️ Usage

Clone the repository to your local machine.

### Streamlit

To run the **Streamlit** app, you can execute the following command on your terminal :

```
streamlit run streamlit/ml_app.py  
```

This will start a local development server and display a URL (http://localhost:8501). Open this URL in your browser to view and interact with the app.

You can change the feature values and the predicted price will be automatically updated at the bottom of the web page.

To stop running the app you can use the shortcut `Ctrl+C` in the terminal.

A deployed version is also available on *Streamlit Community Cloud* at: https://immoeliza-deployment-gb.streamlit.app/

### FastAPI

To generate the API with **FastAPI**, you can run the following command in your terminal :

```
fastapi dev fastapi/app.py
```

In a separate terminal, you can run the following command to send a POST request to the localhost with features *property_type*, *province* and *livable_surface* in a JSON format :

```
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"property_type": "House", "province":"Brussels", "livable_surface":170}'
```

The API will send a response with the predicted price and the status of the response in a JSON format (for example *{"prediction":100000, "status":200}*).

The documentation can be viewed at url http://localhost:8000/docs.

A *Docker* image can be generated with the following commands :

```
docker build -t myimage .
docker run -d --name mycontainer -p 80:80 myimage
```

The Docker image is used to deploy the API on [render](https://render.com/).

The API is available at url https://immoeliza-deployment-5yks.onrender.com

## ⏱️ Timeline

This project was completed in five days.

## 📌 Personal Situation
This project was done as part of the AI Bootcamp at BeCode.org by Gaetan Bricteux ([LinkedIn](https://www.linkedin.com/in/gaëtan-bricteux)).
