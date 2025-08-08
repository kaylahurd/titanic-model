# Titanic Survival Predictor (Machine Learning)

This project trains a machine learning model to predict Titanic passenger survival based on their class, sex, and age. Built with Python, Pandas, and Scikit-learn.

## Dataset
- [`titanic.csv`](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)
- Source: [DataScienceDojo on GitHub](https://github.com/datasciencedojo/datasets)

## What It Does
- Loads and cleans real Titanic data
- Trains a Random Forest Classifier
- Evaluates the model on test data (accuracy ~80%)
- Shows which features matter most
- Includes a mini CLI demo for trying predictions
- Saves the model to disk for reuse

## Feature Importance
Age 0.437833
Sex 0.396858
Pclass 0.165308



## Demo
Run the model and test predictions interactively:

```bash
python3 titanic_baseline.py
