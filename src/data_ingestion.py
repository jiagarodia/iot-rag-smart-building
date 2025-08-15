import pandas as pd
import time

def simulate_stream(csv_path, interval=2):
    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        yield row.to_dict()
        time.sleep(interval)

if __name__ == "__main__":
    for reading in simulate_stream("data/sample_sensor_data.csv"):
        print(reading)
