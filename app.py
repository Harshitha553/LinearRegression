import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="California Housing Prediction",
    layout="wide"
)

st.title("🏠 California Housing Price Prediction")
st.write("Linear Regression with Data Preprocessing & Visualization")

# -------------------------------
# LOAD DATASET
# -------------------------------
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.header("Options")

show_data = st.sidebar.checkbox("Show Dataset")
show_stats = st.sidebar.checkbox("Show Statistics")
show_missing = st.sidebar.checkbox("Show Missing Values")
show_visualization = st.sidebar.checkbox("Show Visualizations")


# -------------------------------
# DISPLAY DATA
# -------------------------------
if show_data:
    st.subheader("Dataset")
    st.dataframe(df.head())


# -------------------------------
# DATA PREPROCESSING
# -------------------------------
st.subheader("Data Preprocessing")

# Introduce artificial missing values for demo
df.iloc[5:10,0] = np.nan

# Find missing values
missing = df.isnull().sum()

if show_missing:
    st.write("Missing Values:")
    st.write(missing)

# Fill missing values
df.fillna(df.mean(), inplace=True)

st.success("Missing values handled using Mean Imputation")


# -------------------------------
# DATA STATISTICS
# -------------------------------
if show_stats:
    st.subheader("Statistical Summary")
    st.write(df.describe())


# -------------------------------
# VISUALIZATION
# -------------------------------
if show_visualization:

    st.subheader("Visualizations")

    col1,col2 = st.columns(2)

    with col1:
        st.write("Distribution of House Prices")

        fig,ax=plt.subplots()

        ax.hist(df["Price"],bins=30)

        ax.set_xlabel("Price")
        ax.set_ylabel("Count")

        st.pyplot(fig)

    with col2:

        st.write("Median Income vs House Price")

        fig,ax=plt.subplots()

        ax.scatter(
            df["MedInc"],
            df["Price"]
        )

        ax.set_xlabel("Median Income")
        ax.set_ylabel("House Price")

        st.pyplot(fig)

    st.write("Correlation Heatmap")

    corr=df.corr()

    fig,ax=plt.subplots(figsize=(10,6))

    heat=ax.imshow(corr)

    plt.colorbar(heat)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))

    ax.set_xticklabels(
        corr.columns,
        rotation=90
    )

    ax.set_yticklabels(
        corr.columns
    )

    st.pyplot(fig)


# -------------------------------
# MODEL BUILDING
# -------------------------------

X=df.drop("Price",axis=1)
y=df["Price"]

X_train,X_test,y_train,y_test= train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model=LinearRegression()

model.fit(
    X_train,
    y_train
)

# Predictions
y_pred=model.predict(X_test)

# -------------------------------
# METRICS
# -------------------------------

st.subheader("Model Performance")

mse=mean_squared_error(
    y_test,
    y_pred
)

rmse=np.sqrt(mse)

mae=mean_absolute_error(
    y_test,
    y_pred
)

r2=r2_score(
    y_test,
    y_pred
)

c1,c2,c3,c4=st.columns(4)

c1.metric("R² Score",round(r2,3))
c2.metric("MSE",round(mse,3))
c3.metric("RMSE",round(rmse,3))
c4.metric("MAE",round(mae,3))


# -------------------------------
# USER INPUT
# -------------------------------

st.subheader("Predict House Price")

MedInc=st.slider(
    "Median Income",
    0.0,
    15.0,
    3.0
)

HouseAge=st.slider(
    "House Age",
    1.0,
    50.0,
    20.0
)

AveRooms=st.slider(
    "Average Rooms",
    1.0,
    15.0,
    5.0
)

AveBedrms=st.slider(
    "Average Bedrooms",
    0.5,
    5.0,
    1.0
)

Population=st.slider(
    "Population",
    1,
    5000,
    1000
)

AveOccup=st.slider(
    "Average Occupancy",
    1.0,
    10.0,
    3.0
)

Latitude=st.slider(
    "Latitude",
    32.0,
    42.0,
    35.0
)

Longitude=st.slider(
    "Longitude",
    -125.0,
    -114.0,
    -120.0
)

input_data=pd.DataFrame({

"MedInc":[MedInc],
"HouseAge":[HouseAge],
"AveRooms":[AveRooms],
"AveBedrms":[AveBedrms],
"Population":[Population],
"AveOccup":[AveOccup],
"Latitude":[Latitude],
"Longitude":[Longitude]

})

if st.button("Predict"):

    prediction=model.predict(
        input_data
    )

    st.success(
        f"Predicted House Price: ${prediction[0]*100000:.2f}"
    )