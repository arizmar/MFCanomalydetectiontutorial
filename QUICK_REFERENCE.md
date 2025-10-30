# Anomaly Detection Quick Reference

## 🎯 One-Page Cheat Sheet

### The Big Picture
```
Raw Data → Feature Engineering → Machine Learning → Anomaly Detection → Alerts
```

---

## 📊 Core Concepts in 30 Seconds

### What is Anomaly Detection?
Finding unusual patterns in data that don't match normal behavior.

### Why Feature Engineering?
Raw data is hard for algorithms to understand. Features are meaningful transformations that highlight anomalies.

### How Does Isolation Forest Work?
Anomalies are different, so they're easier to "isolate" (separate) from normal data. The algorithm builds decision trees and counts how many steps it takes to isolate each point.

---

## 🔧 Key Components

### 1. Data Generation
```python
# Normal data = setpoint + noise + patterns
flow = 100 + random_noise + periodic_wave + slow_drift
```

### 2. Anomaly Types
| Type | Description | Detection Feature |
|------|-------------|------------------|
| **Spike** | Sudden jump/drop | High `difference` |
| **Drift** | Gradual change | Consistent `rate_of_change` |
| **Stuck** | Flatline | Low `rolling_std` |
| **Outlier** | Random bad reading | High `abs_difference` |

### 3. Features (14 total)
```python
# Statistical
- rolling_mean       # Smoothed average
- rolling_std        # Variability

# Change-based
- difference         # Point-to-point change
- rate_of_change     # Trend direction

# Domain-specific
- setpoint_deviation # How far from target
- valve_deviation    # Control mismatch
```

### 4. Model Training
```python
model = IsolationForest(
    contamination=0.05,   # Expected 5% anomalies
    n_estimators=100      # Number of trees
)
model.fit(scaled_features)
```

### 5. Prediction
```python
predictions = model.predict(new_data)
# -1 = Anomaly, +1 = Normal

scores = model.score_samples(new_data)
# Lower score = more anomalous
```

---

## 📈 Performance Metrics

### Confusion Matrix
```
                Predicted
           Normal  | Anomaly
Actual -------------------|
Normal     TN     |   FP
Anomaly    FN     |   TP
```

- **TN** (True Negative): Correctly said normal ✓
- **TP** (True Positive): Correctly found anomaly ✓
- **FP** (False Positive): False alarm ✗ (wastes time)
- **FN** (False Negative): Missed anomaly ✗ (dangerous!)

### Key Metrics
```python
Precision = TP / (TP + FP)  # How accurate are alerts?
Recall    = TP / (TP + FN)  # How many problems caught?
Accuracy  = (TP + TN) / All # Overall correctness
```

**Trade-off:**
- ↑ Sensitivity → ↑ Recall, ↑ False Positives
- ↓ Sensitivity → ↓ False Positives, ↓ Recall

---

## ⚙️ Common Parameters to Tune

### Contamination
```python
contamination=0.01  # Strict (1% expected anomalies)
contamination=0.05  # Balanced (5% expected)
contamination=0.10  # Sensitive (10% expected)
```
**Rule:** Set to expected anomaly rate in your data

### Window Sizes
```python
rolling(window=10)   # Short-term (responsive)
rolling(window=30)   # Medium-term (balanced)
rolling(window=100)  # Long-term (smooth)
```
**Rule:** Larger window = smoother, less sensitive to noise

### Number of Estimators
```python
n_estimators=50    # Fast, less accurate
n_estimators=100   # Balanced (default)
n_estimators=200   # Slower, more accurate
```
**Rule:** More trees = better but slower

---

## 🚨 Troubleshooting

### Problem: Too many false alarms
**Solutions:**
- Decrease contamination (e.g., 0.10 → 0.05)
- Increase rolling window size
- Remove noisy features
- Train on more normal data

### Problem: Missing real anomalies
**Solutions:**
- Increase contamination (e.g., 0.05 → 0.10)
- Add more discriminating features
- Decrease rolling window size
- Check if training data includes anomalies (shouldn't!)

### Problem: Stuck sensor not detected
**Solution:** Ensure `rolling_std` feature is included

### Problem: Drift not detected
**Solution:** Ensure `rate_of_change` feature is included

---

## 💻 Code Snippets

### Load Real Data
```python
df = pd.read_csv('your_data.csv')
# Ensure it has: timestamp, flow_rate, temperature, pressure, etc.
```

### Quick Feature Engineering
```python
df['rolling_mean'] = df['flow_rate'].rolling(10).mean()
df['difference'] = df['flow_rate'].diff()
df['deviation'] = df['flow_rate'] - df['setpoint']
```

### Train on Normal Data Only
```python
# Use only known normal periods
df_normal = df[df['timestamp'] < '2025-01-01']
detector.train_isolation_forest(df_normal, contamination=0.05)
```

### Real-Time Monitoring
```python
# For each new data point:
new_features = engineer_features(new_data)
is_anomaly = detector.predict(new_features)
if is_anomaly:
    send_alert()
```

---

## 📚 Formula Reference

### Z-Score (Standardization)
```
z = (x - mean) / std_dev
```
Makes features comparable

### Rolling Mean
```
rolling_mean[i] = mean(data[i-window:i])
```
Smooths noise

### First Difference
```
diff[i] = data[i] - data[i-1]
```
Detects sudden changes

### Standard Deviation
```
std = sqrt(mean((x - mean)²))
```
Measures variability

---

## 🎓 Learning Path

1. **Start Here:** Run `interactive_tutorial.ipynb`
2. **Deep Dive:** Read `TUTORIAL.md`
3. **Production Use:** Modify `mfc_anomaly_detection.py`
4. **Reference:** Use this quick guide

---

## 🔑 Key Success Factors

✅ **DO:**
- Understand your data first (visualize!)
- Start with simple features
- Train on clean, normal data
- Validate with domain experts
- Iterate and improve

❌ **DON'T:**
- Train on data with anomalies
- Use too many correlated features
- Ignore false positives
- Deploy without testing
- Forget to retrain periodically

---

## 📞 Quick Commands

### Run the full system
```bash
python mfc_anomaly_detection.py
```

### Open interactive notebook
```bash
jupyter notebook interactive_tutorial.ipynb
```

### Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🧠 Mental Models

### Think of anomaly detection like...

**Security Guard:**
- Learns what "normal" looks like
- Flags anything unusual
- Sometimes false alarms (better safe than sorry)

**Medical Diagnosis:**
- Normal = healthy patterns
- Anomaly = symptom of problem
- Early detection prevents bigger issues

**Quality Control:**
- Monitor production line
- Catch defects automatically
- Reduce waste and downtime

---

## 📊 Typical Results

### Good Model:
- Accuracy: >90%
- Precision: 40-80%
- Recall: 40-70%
- Few missed critical anomalies

### Needs Improvement:
- Many false positives (precision <20%)
- Missing obvious anomalies (recall <20%)
- Random-looking detections

---

## 🎯 Project Checklist

Before deployment:
- [ ] Collected representative normal data
- [ ] Visualized data to understand patterns
- [ ] Engineered domain-specific features
- [ ] Trained and validated model
- [ ] Tested on real scenarios
- [ ] Set appropriate thresholds
- [ ] Documented alert procedures
- [ ] Planned for model updates

---

## 💡 Pro Tips

1. **Visualize first, model second** - Understand your data!
2. **Domain knowledge > fancy algorithms** - Good features matter most
3. **Start conservative** - Better to under-alert initially
4. **Log everything** - Track false positives to improve
5. **Retrain regularly** - Systems change over time
6. **Test edge cases** - What about startup? Shutdown? Maintenance?

---

**Remember:** Perfect detection is impossible. Goal is to catch most problems with acceptable false alarm rate!

---

## 📖 Additional Resources

- `README.md` - Project overview and usage
- `TUTORIAL.md` - Complete beginner's guide
- `interactive_tutorial.ipynb` - Hands-on experiments
- `mfc_anomaly_detection.py` - Full implementation

**Questions?** Check TUTORIAL.md or experiment in the notebook!
