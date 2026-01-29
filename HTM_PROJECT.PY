import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from htm.bindings.sdr import SDR
from htm.bindings.algorithms import SpatialPooler, TemporalMemory, Predictor
from htm.bindings.encoders import ScalarEncoder
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

# --- Task 1: Multivariate Dataset Generation (5 Features) ---
def generate_multivariate_data(n=10000):
    np.random.seed(42)
    time = np.linspace(0, 100, n)
    
    # Feature 1: Primary signal (Target)
    target = 50 + 20 * np.sin(0.5 * time) + (time * 0.05) + np.random.normal(0, 2, n)
    # Feature 2-5: Correlated features
    f2 = target * 0.8 + np.random.normal(0, 1, n)
    f3 = np.roll(target, 10) * 0.5 + np.random.normal(0, 1, n) # Lagged correlation
    f4 = 100 - target + np.random.normal(0, 2, n) # Inverse correlation
    f5 = np.sin(0.1 * time) * 10 + np.random.normal(0, 1, n)
    
    # Inject Anomalies in target
    target[3000:3030] += 45
    target[7000:7050] -= 30
    
    df = pd.DataFrame({'target': target, 'f2': f2, 'f3': f3, 'f4': f4, 'f5': f5})
    return df

# --- Task 2 & 5: Modular HTM Class ---
class HTMSystem:
    def __init__(self, min_val, max_val):
        # Hyperparameters chosen for high-dimensional stability
        self.encoder = ScalarEncoder(n=512, w=21, minval=min_val, maxval=max_val, clipInput=True)
        self.sp = SpatialPooler(inputDimensions=(512,), columnDimensions=(2048,), 
                                potentialPct=0.8, globalInhibition=True, sparseThreshold=0.1)
        self.tm = TemporalMemory(columnDimensions=(2048,), cellsPerColumn=32, 
                                 activationThreshold=12, initialPerm=0.21, connectedPerm=0.3)
        self.predictor = Predictor(steps=[1])

    def step(self, value):
        sdr = self.encoder.encode(value)
        active_cols = SDR(self.sp.getColumnDimensions())
        self.sp.compute(sdr, True, active_cols)
        self.tm.compute(active_cols, learn=True)
        self.predictor.learn(0, active_cols, int(value))
        return self.predictor.predict(0).get(1, value), self.tm.getAnomalyScore()

# --- Task 3 & 4: Training, Forecasting, and Benchmarking ---
data_df = generate_multivariate_data()
target_vals = data_df['target'].values
train_size = 8000
test_data = target_vals[train_size:]

# 1. Run HTM
model = HTMSystem(min(target_vals), max(target_vals))
htm_preds = []
htm_anomalies = []
for v in target_vals:
    p, a = model.step(v)
    htm_preds.append(p)
    htm_anomalies.append(a)

htm_test_preds = htm_preds[train_size:]

# 2. Run Benchmark (SARIMAX)
print("Fitting SARIMAX benchmark...")
sarimax_model = SARIMAX(target_vals[:train_size], order=(1, 1, 1), seasonal_order=(0, 0, 0, 0))
sarimax_res = sarimax_model.fit(disp=False)
sarimax_preds = sarimax_res.forecast(steps=len(test_data))

# Metrics
htm_rmse = np.sqrt(mean_squared_error(test_data, htm_test_preds))
sarimax_rmse = np.sqrt(mean_squared_error(test_data, sarimax_preds))

print(f"HTM RMSE: {htm_rmse:.4f}")
print(f"SARIMAX RMSE: {sarimax_rmse:.4f}")

# Visualization
plt.figure(figsize=(12, 5))
plt.plot(test_data, label='Actual', alpha=0.5)
plt.plot(htm_test_preds, label='HTM Prediction', color='green')
plt.plot(sarimax_preds, label='SARIMAX Prediction', color='red', linestyle='--')
plt.legend()
plt.title("HTM vs SARIMAX Benchmarking")
plt.show()
