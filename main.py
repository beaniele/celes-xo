from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load data.csv from the same folder as this script
csv_path = Path(__file__).parent / "data.csv"
df = pd.read_csv(csv_path)
pass_condition = (df['cadence'] >= 20 and df['cadence'] <= 120) and (df['au'] >= 1.0) and (df['mass'] <= 13) and (df['eccent'] >= 0.0001 or df['eccent'] <= 1.0)
df['Status'] = 'Fail'
df.loc[pass_condition, 'Status'] = 'Pass'

df.to_csv('data.csv', index=False)

print(df.columns.tolist())

df.columns = df.columns.str.strip()

x = df.drop(columns=["Rate"])
y = df["Rate"]

# 3. Build and train the model
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(x.values, y)

feature_names = list(x.columns)
print(f"Model Trained. Categories: {list(model.classes_)}\n")

while True:
    raw = input(f"Enter {len(feature_names)} numbers ({','.join(feature_names)}),"
                "separated by commas (or 'k' to quit):")
    if raw.strip().lower() == 'k':
        print("Disposing...")
        action = input(f"Are you sure you want to quit?: ")
        if action == "yes":
            print("Disposing...")
            print("Model disposed.")
            break
        else:
            print("Disposal canceled. Celes-xo booting up...")
            continue
    try:
        values = [float(v) for v in raw.split(",")]
        if len(values) != len(feature_names):
            print(f"Please enter exactly {len(feature_names)} numbers.\n")
            continue
        prediction = model.predict([values])[0]
        confidence = model.predict_proba([values]).max()
        print(f"--> {prediction} (confidence:{confidence: .0%})\n")
    except ValueError:
        print("I'm sorry. I cannot process this value. Please enter the appropriate values above.\n")
        continue
