
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv('survey lung cancer.csv')

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

print("Original Data Loaded:", df.shape)

# ----------------------------
# Data Cleaning
# ----------------------------
df = df.drop_duplicates()

# Fill missing numeric values
df = df.fillna(df.mean(numeric_only=True))

print("After Cleaning:", df.shape)

# ----------------------------
# Encode Categorical Columns
# ----------------------------
gender_encoder = LabelEncoder()
target_encoder = LabelEncoder()

# Encode GENDER
df['GENDER'] = gender_encoder.fit_transform(df['GENDER'])

# Encode LUNG_CANCER (YES/NO)
df['LUNG_CANCER'] = target_encoder.fit_transform(df['LUNG_CANCER'])

# ----------------------------
# Feature Selection
# ----------------------------
corr = df.corr()['LUNG_CANCER'].abs()

features = corr[corr > 0.1].index.drop('LUNG_CANCER')

print("\nCorrelations:")
print(corr)

print("\nSelected Features:")
print(list(features))

# ----------------------------
# Prepare Data
# ----------------------------
X = df[features]
y = df['LUNG_CANCER']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# Train Model
# ----------------------------
model = LogisticRegression(
    solver='liblinear',
    max_iter=1000
)

model.fit(X_train, y_train)

# ----------------------------
# Evaluate Model
# ----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy: {:.2f}%".format(accuracy * 100))

# ----------------------------
# Prediction on New Data
# ----------------------------
test_df = pd.read_csv('test_data.csv')

# Clean column names
test_df.columns = test_df.columns.str.strip()

# Encode GENDER in test data
if 'GENDER' in test_df.columns:
    test_df['GENDER'] = gender_encoder.transform(test_df['GENDER'])

# If test file accidentally contains target column, remove it
if 'LUNG_CANCER' in test_df.columns:
    test_df = test_df.drop(columns=['LUNG_CANCER'])

# Keep only selected features
X_new = test_df[features]

# Predict
predictions = model.predict(X_new)

# Convert numeric prediction back to YES/NO
predictions = target_encoder.inverse_transform(predictions)

print("\nPredictions:")
print(predictions)