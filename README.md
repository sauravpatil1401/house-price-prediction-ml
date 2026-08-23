# 🏠 House Price Prediction ML

A Machine Learning-based web application that predicts the estimated selling price of a residential property using property-related features such as area, bedrooms, bathrooms, kitchen, hall, balcony, and location.

## 📌 Project Overview

House prices depend on several factors such as property area, number of rooms, location, and other facilities. This project uses Machine Learning to estimate the price of a house based on these features.

The project follows a complete Machine Learning workflow:

**Data Collection → Data Cleaning → EDA → Feature Preprocessing → Model Training → Prediction → Evaluation → Deployment**

A **Linear Regression** model is used for price prediction, and the trained model is integrated into a **Streamlit web application** for user-friendly predictions.

---

## 🎯 Objectives

The main objectives of this project are:

- Predict the estimated selling price of a house.
- Perform data cleaning and preprocessing.
- Analyze the dataset using Exploratory Data Analysis (EDA).
- Convert categorical location data into numerical form.
- Train and evaluate a Machine Learning regression model.
- Provide predictions through a simple Streamlit application.
- Estimate monthly rent based on the predicted selling price.

---

## ✨ Features

- House price prediction
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Missing-value handling
- Duplicate-value handling
- Location encoding
- Feature selection
- Train-test split
- Linear Regression model
- Model evaluation
- Streamlit web application
- Market-price comparison
- Estimated monthly rent
- Saved trained model using Joblib

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Data Analysis
- Pandas
- NumPy

### Machine Learning
- Scikit-learn

### Visualization
- Matplotlib

### Web Application
- Streamlit

### Model Persistence
- Joblib

### Development Tools
- VS Code
- Git
- GitHub

---

## 📊 Dataset

The dataset contains property-related information used to train the Machine Learning model.

### Features

| Feature | Description |
|---|---|
| Area | Property area in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Kitchen | Number of kitchens |
| Hall | Number of halls |
| Balcony | Number of balconies |
| Location | Rural, Semi-Urban, or Urban |
| Price | House selling price |

### Target Variable

**Price**

The model learns the relationship between the input property features and the house price.

---

## 🔄 Machine Learning Workflow

```text
                    Dataset
                       ↓
                Data Cleaning
                       ↓
             Exploratory Data Analysis
                       ↓
             Feature Preprocessing
                       ↓
              Location Encoding
                       ↓
                Feature Selection
                       ↓
                Train-Test Split
                       ↓
                 Model Training
                       ↓
                   Prediction
                       ↓
               Model Evaluation
                       ↓
            Streamlit Web Application
