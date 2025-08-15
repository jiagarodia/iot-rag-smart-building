import numpy as np

def detect_anomaly(value, mean, std):
    z_score = (value - mean) / std
    return abs(z_score) > 3  # 3-sigma rule

if __name__ == "__main__":
    values = [150, 152, 149, 151, 180]
    mean, std = np.mean(values), np.std(values)
    for v in values:
        if detect_anomaly(v, mean, std):
            print(f"Anomaly detected: {v}")
