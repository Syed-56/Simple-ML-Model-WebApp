# Algerian Forest Fires - FWI Prediction

A simple end-to-end machine learning project that predicts the Fire Weather Index (FWI) 
based on weather and fuel moisture conditions, using data from two regions in Algeria.

## About the Dataset

The dataset has 244 records collected between June and September 2012, combining data 
from two regions - Bejaia (north-east Algeria) and Sidi Bel Abbes (north-west Algeria). 
It includes weather readings like temperature, relative humidity, wind speed, rain, along 
with fire indices like FFMC, DMC, DC, ISI, BUI, and FWI.

For this project, FWI is treated as the target variable, and the rest of the features 
are used to predict it.

## What Was Done

**1. Data Cleaning**
- Merged the two region datasets and added a `Region` column to tell them apart
- Removed a couple of null/duplicate rows that came from merging
- Fixed inconsistent spacing in column names and in the `Classes` column values
- Converted columns to the correct data types (int/float)

**2. Exploratory Data Analysis**
- Looked at distributions of all features using histograms
- Checked the fire vs not-fire split with a pie chart
- Plotted a correlation heatmap to see how features relate to each other and to FWI
- Did a month-wise fire count analysis per region (turns out August had the most fires by far)

**3. Feature Selection**
- Checked for multicollinearity - features that were too highly correlated with each other
- Used a correlation threshold (0.85) to drop a couple of redundant features (BUI, DC)

**4. Feature Scaling**
- Standardized the data using `StandardScaler` before feeding it into the models

**5. Model Training**
- Tried Linear Regression, Ridge, Lasso, and Elastic Net
- Also used the CV versions (RidgeCV, LassoCV, ElasticNetCV) to auto-tune the alpha 
  hyperparameter instead of guessing it
- Ridge Regression gave the best result, around 98% R² score, so that's the one used 
  in the final app

**6. Saving the Model**
- Pickled the trained Ridge model and the fitted scaler so they could be reused without 
  retraining

**7. Web App**
- Built a small Flask app with two pages - a home page and a form where you can enter 
  the weather values
- On submit, the form data goes through the saved scaler, then into the Ridge model, 
  and the predicted FWI is shown back on the page

**8. Deployment**
- Pushed the code to GitHub
- Set up AWS Elastic Beanstalk to actually host and run the app
- Connected GitHub to Beanstalk using AWS CodePipeline, so any new push gets deployed 
  automatically

## Tech Used

- Python, Pandas, NumPy
- Matplotlib, Seaborn (for plots)
- Scikit-learn (models, scaling, metrics)
- Flask (web app)
- AWS Elastic Beanstalk + CodePipeline (deployment)

## Running It Locally

```bash
pip install -r requirements.txt
python application.py
```

Then open `http://localhost:5000` in the browser.

## Notes

This was mainly done as a learning project to practice the full pipeline - starting 
from raw data all the way to a deployed app - rather than to build something 
production-ready. There's definitely room to try other models (like Random Forest or 
Gradient Boosting) to push the accuracy further.
