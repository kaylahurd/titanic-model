# titanic_baseline.py
# Goal: load data -> clean -> train -> evaluate -> predict -> (optional) save model

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib  # for saving/loading models

# ---------- 1) Load the data ----------
# We use a public Titanic CSV. Each row = a passenger; columns = attributes.
df = pd.read_csv("titanic.csv")


# ---------- 2) Select columns & clean/encode ----------
# We'll predict 'Survived' using a small set of easy features.
# Text -> numbers: Sex becomes 0/1; fill missing Age with mean.
df = df[['Survived', 'Pclass', 'Sex', 'Age']]  # keep only what we need
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})  # encode text to numbers
df['Age'] = df['Age'].fillna(df['Age'].mean())       # handle missing values

# Features (inputs X) and target (label y)
X = df[['Pclass', 'Sex', 'Age']]
y = df['Survived']

# ---------- 3) Train/test split ----------
# We keep 20% aside as "test" data to check generalization.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ---------- 4) Choose & train a model ----------
# RandomForest is a good, forgiving starter model.
model = RandomForestClassifier(
    n_estimators=200,   # number of trees
    max_depth=None,     # let trees grow until they naturally stop
    random_state=42
)
model.fit(X_train, y_train)  # learn patterns from training data

# ---------- 5) Evaluate ----------
# We predict on the data the model hasn't seen (X_test).
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.3f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------- 6) Quick feature importance ----------
# Shows which inputs the model leaned on the most.
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importance:")
print(importances)

# ---------- 7) Tiny interactive demo ----------
# Try a single prediction with your own inputs (press Enter to skip).
def try_demo():
    print("\n--- Demo: predict survival for a single passenger ---")
    try:
        # Simple input parsing with defaults if you just press Enter
        pclass = int(input("Ticket class (1, 2, or 3) [default 2]: ") or 2)
        sex_str = (input("Sex ('male' or 'female') [default female]: ") or "female").strip().lower()
        sex = 1 if sex_str == "female" else 0
        age = float(input("Age (years) [default 30]: ") or 30)

        demo_X = pd.DataFrame([[pclass, sex, age]], columns=['Pclass', 'Sex', 'Age'])
        demo_pred = model.predict(demo_X)[0]
        print("Prediction:", "Survived" if demo_pred == 1 else "Did not survive")
    except Exception as e:
        print("Skipping demo (invalid input).", e)

try_demo()

# ---------- 8) Save model ----------
joblib.dump(model, "titanic_random_forest.joblib")
print("\nSaved model to titanic_random_forest.joblib")
