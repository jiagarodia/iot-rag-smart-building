import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train_predictive_model(data_path):
    df = pd.read_csv(data_path)
    X = df[['temperature','humidity','vibration','energy_usage']]
    y = (df['vibration'] > 0.04).astype(int)  # simple failure condition
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model

if __name__ == "__main__":
    model = train_predictive_model("data/sample_sensor_data.csv")
    print(model.predict([[25.5, 58, 0.06, 150]]))
