import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# Same real-life constraints as views.py and label_dataset.py
MAX_STUDY_HOURS_PER_DAY = 12
MIN_SLEEP_HOURS = 4
MAX_SLEEP_HOURS = 12
HOURS_IN_DAY = 24


def train():
    # 1. Load the dataset
    df = pd.read_csv('Student_Performance.csv')

    # 2. Keep only realistic rows: 24h day, healthy study/sleep, so the model doesn't learn from impossible data
    study_ok = (df['Hours Studied'] > 0) & (df['Hours Studied'] <= MAX_STUDY_HOURS_PER_DAY)
    sleep_ok = (df['Sleep Hours'] >= MIN_SLEEP_HOURS) & (df['Sleep Hours'] <= MAX_SLEEP_HOURS)
    day_ok = (df['Hours Studied'] + df['Sleep Hours']) <= HOURS_IN_DAY
    other_ok = (df['Previous Scores'] >= 0) & (df['Previous Scores'] <= 100) & (df['Sample Question Papers Practiced'] >= 0)
    df = df[study_ok & sleep_ok & day_ok & other_ok].copy()

    # 3. Convert 'Extracurricular Activities' to numeric (Yes=1, No=0)
    df['Extracurricular Activities'] = LabelEncoder().fit_transform(df['Extracurricular Activities'])

    # 4. Define features (X) and target (y)
    X = df[['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 'Sleep Hours', 'Sample Question Papers Practiced']]
    y = df['Performance Index']

    # 5. Split data into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 6. Train on realistic data only
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # 7. Save the model
    joblib.dump(model, 'performance/model.pkl')

    print("Model trained on realistic patterns only and saved successfully!")

# Run this script from Django shell or directly
if __name__ == "__main__":
    train()
