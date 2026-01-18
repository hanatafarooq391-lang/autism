import pandas as pd
from scipy.io import arff
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Load Data
data, meta = arff.loadarff('Autism-Child-Data.arff')
df = pd.DataFrame(data)

# 2. Cleaning
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.decode('utf-8')
df = df.replace('?', pd.NA).dropna()

# Encoding
label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object' and col != 'Class/ASD':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

le_target = LabelEncoder()
df['Class/ASD'] = le_target.fit_transform(df['Class/ASD'])

# Features (Result drop kiya hai leakage se bachne ke liye)
X = df.drop(['Class/ASD', 'result'], axis=1)
y = df['Class/ASD']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Model Comparison
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "SVM": SVC(kernel='linear', probability=True)
}

comparison_results = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    comparison_results[name] = acc

# 4. Save
joblib.dump(models["SVM"], 'asd_model.pkl') 
joblib.dump(label_encoders, 'encoders.pkl')
joblib.dump(X.columns.tolist(), 'features.pkl')
joblib.dump(comparison_results, 'comparison.pkl')

print("Training Complete. Model Saved!")