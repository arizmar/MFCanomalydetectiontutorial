# Anomaly Detection Tutorial: A Beginner's Guide

## Table of Contents
1. [What is Anomaly Detection?](#what-is-anomaly-detection)
2. [Mass Flow Controllers (MFC) Basics](#mass-flow-controllers-basics)
3. [Step-by-Step Code Walkthrough](#step-by-step-code-walkthrough)
4. [Understanding Machine Learning Concepts](#understanding-machine-learning-concepts)
5. [Interpreting Results](#interpreting-results)

---

## What is Anomaly Detection?

### The Basic Idea

Imagine you're monitoring your car's engine temperature. Normally it stays around 90°C. If it suddenly jumps to 120°C or gradually climbs to 105°C, something is wrong. **Anomaly detection** is the process of automatically identifying these unusual patterns.

### Types of Anomalies We Detect

1. **Spike/Drop**: Sudden jump or fall
   - Example: Flow rate goes from 100 to 150 instantly
   - Like a sudden fever spike

2. **Drift**: Gradual change over time
   - Example: Flow rate slowly increases from 100 to 110 over an hour
   - Like your car slowly losing tire pressure

3. **Sensor Failure**: Equipment malfunction
   - Example: Flow rate stuck at 87.3 for minutes
   - Like a frozen speedometer

4. **Outlier**: Random incorrect reading
   - Example: One reading shows 250 when everything else is 100
   - Like a GPS glitch showing you in the ocean

---

## Mass Flow Controllers (MFC) Basics

### What is an MFC?

A Mass Flow Controller regulates the flow of gas in industrial processes (like semiconductor manufacturing). Think of it like a smart faucet that:
- Measures how much gas is flowing
- Adjusts a valve to maintain the desired flow rate
- Reports temperature, pressure, and other readings

### Key Measurements

```
Setpoint = 100 sccm (what you want)
Flow Rate = 99.5 sccm (what you're actually getting)
Temperature = 25°C (affects gas density)
Pressure = 15 PSI (affects gas flow)
Valve Position = 85% (how open the valve is)
```

**sccm** = Standard Cubic Centimeters per Minute (a flow rate unit)

---

## Step-by-Step Code Walkthrough

### STEP 1: Generating Synthetic Data

Let's break down the `generate_normal_data()` function:

```python
def generate_normal_data(self, setpoint=100.0, noise_level=0.5):
```

**What's happening:**
- We're creating fake (but realistic) MFC data to test our algorithm
- In real life, you'd use data from actual sensors

#### 1.1 Creating Timestamps

```python
timestamps = pd.date_range(
    start=datetime.now(),
    periods=self.n_samples,
    freq=f'{int(1/self.sampling_rate)}s'
)
```

**Explanation:**
- Creates a time series (like 10,000 time points)
- Each point is 1 second apart (if sampling_rate=1.0 Hz)
- Hz = times per second (1 Hz = once per second)

**Example output:**
```
2025-10-30 10:00:00
2025-10-30 10:00:01
2025-10-30 10:00:02
...
```

#### 1.2 Base Flow with Noise

```python
base_flow = setpoint + np.random.normal(0, noise_level, self.n_samples)
```

**Explanation:**
- Start with the setpoint (100 sccm)
- Add random noise (real sensors aren't perfect!)
- `np.random.normal(0, noise_level)` creates random numbers around 0
  - Mean = 0 (centered around setpoint)
  - Std deviation = 0.5 (most values within ±0.5)

**Why?** Real sensors fluctuate slightly: 100.2, 99.8, 100.1, etc.

#### 1.3 Periodic Variation

```python
periodic_variation = 2 * np.sin(2 * np.pi * time_index / 500)
```

**Explanation:**
- Adds a wave pattern (up and down)
- `sin()` creates a smooth wave
- Period = 500 samples (goes up and down every 500 seconds)
- Amplitude = 2 (varies by ±2 sccm)

**Why?** Real processes have natural oscillations (like temperature cycles in a room)

**Visual:**
```
Flow
103 |    /\        /\
101 |   /  \      /  \
100 |  /    \    /    \
 99 | /      \  /      \
 97 |/        \/        \
    +---------------------> Time
```

#### 1.4 Slow Drift

```python
slow_drift = 0.5 * np.sin(2 * np.pi * time_index / 2000)
```

**Explanation:**
- Very slow variation over 2000 samples
- Simulates long-term effects (calibration drift, temperature changes)
- Amplitude = 0.5 (smaller effect)

#### 1.5 Temperature and Pressure

```python
temperature = 25 + np.random.normal(0, 0.2, self.n_samples) + \
              0.5 * np.sin(2 * np.pi * time_index / 1000)
```

**Explanation:**
- Base temperature = 25°C
- Small random noise (±0.2°C)
- Slow oscillation (room temperature cycles)

**Why track these?** They affect flow measurements and can indicate problems

#### 1.6 Valve Position

```python
valve_position = (flow_rate / setpoint) * 100
valve_position = np.clip(valve_position, 0, 100)
```

**Explanation:**
- If flow = 100 and setpoint = 100, valve should be 100% open
- If flow = 50 and setpoint = 100, valve should be 50% open
- `np.clip()` ensures it stays between 0% and 100%

**Why important?** If flow is low but valve is 100% open, there's a problem!

---

### STEP 2: Injecting Anomalies

Now we deliberately add problems to the data so we can teach the algorithm to find them.

#### 2.1 Preventing Overlaps

```python
anomalous_indices = set()
target_anomalies = int(len(df) * anomaly_ratio)
```

**Explanation:**
- `anomalous_indices` tracks which time points already have anomalies
- If we want 5% anomalies in 10,000 samples, that's 500 anomalous samples
- We use a `set()` for fast lookup

#### 2.2 The Injection Loop

```python
while len(anomalous_indices) < target_anomalies and attempts < max_attempts:
    idx = np.random.randint(0, len(df))
    anomaly_type = np.random.choice(anomaly_types)
```

**Explanation:**
- Keep going until we've injected enough anomalies
- Pick a random time point
- Pick a random anomaly type

#### 2.3 Spike Anomaly

```python
if anomaly_type == 'spike':
    spike_magnitude = np.random.choice([-1, 1]) * np.random.uniform(20, 50)
    duration = np.random.randint(1, 10)
    df.loc[idx:end_idx, 'flow_rate'] += spike_magnitude
```

**What happens:**
1. Create a spike of 20-50 units (positive or negative)
2. Last for 1-10 seconds
3. Add this to the flow rate

**Visual:**
```
Flow
150 |      ___
100 |_____|   |_____
    +----------------> Time
        ^spike
```

#### 2.4 Drift Anomaly

```python
elif anomaly_type == 'drift':
    drift_magnitude = np.random.uniform(10, 30)
    actual_length = end_idx - idx + 1
    drift_profile = np.linspace(0, drift_magnitude, actual_length)
    df.loc[idx:end_idx, 'flow_rate'] += drift_profile
```

**What happens:**
1. Create a gradual change of 10-30 units
2. `np.linspace()` creates smooth progression: [0, 2, 4, 6, 8, 10, ...]
3. Add this ramp to the flow rate

**Visual:**
```
Flow
130 |          ___
110 |      ___/
100 |_____|
    +----------------> Time
        ^drift starts
```

#### 2.5 Sensor Failure

```python
elif anomaly_type == 'sensor_failure':
    stuck_value = df.loc[idx, 'flow_rate']
    df.loc[idx:end_idx, 'flow_rate'] = stuck_value
```

**What happens:**
1. Grab the current value (e.g., 87.3)
2. Keep reporting that exact value for 10-30 seconds
3. No variation at all (dead giveaway!)

**Visual:**
```
Flow
100 |___  _______  ___
    |   \/       \/
    +----------------> Time
         ^stuck here
```

---

### STEP 3: Feature Engineering

This is where the magic happens! We transform raw data into features the ML algorithm can understand.

#### What are Features?

**Features** are numerical descriptions that help the algorithm recognize patterns.

**Analogy:** If you're identifying dogs vs cats:
- Raw data: A photo (too complex!)
- Features: Has pointy ears? (yes/no), Has long snout? (yes/no), Size? (number)

For MFC data:
- Raw data: flow_rate, temperature, pressure
- Features: How different from normal? How fast is it changing? Is it stuck?

#### 3.1 Rolling Mean

```python
df['flow_rolling_mean'] = df['flow_rate'].rolling(window=10, min_periods=1).mean()
```

**What is it?**
- Average of the last 10 readings
- "Smooths out" noise to see the trend

**Example:**
```
Time  Flow  Rolling_Mean
1     100   100.0
2     102   101.0
3     99    100.3
4     101   100.5
5     98    100.0
...
```

**Why useful?** If the rolling mean suddenly jumps, it's probably an anomaly (not just noise)

#### 3.2 Rolling Standard Deviation

```python
df['flow_rolling_std'] = df['flow_rate'].rolling(window=10, min_periods=1).std()
```

**What is it?**
- How much the last 10 readings vary
- High std = lots of fluctuation
- Low std = stable/stuck

**Example:**
```
Time  Flow  Rolling_Std
1     100   0.0        (first point)
2     102   1.4        (some variation)
3     99    1.5
4     101   1.3
5     98    1.6
10    98    0.05       (stuck! very low std)
```

**Why useful?** Stuck sensors have near-zero std deviation

#### 3.3 First Difference

```python
df['flow_diff'] = df['flow_rate'].diff().fillna(0)
```

**What is it?**
- How much did the value change since last reading?
- Current value - Previous value

**Example:**
```
Time  Flow  Difference
1     100   0         (first point)
2     102   +2        (went up 2)
3     99    -3        (went down 3)
4     150   +51       (HUGE JUMP! Anomaly!)
5     151   +1        (back to normal change)
```

**Why useful?** Spikes have huge differences

#### 3.4 Setpoint Deviation

```python
df['setpoint_deviation'] = df['flow_rate'] - df['setpoint']
df['setpoint_deviation_pct'] = (df['setpoint_deviation'] / df['setpoint']) * 100
```

**What is it?**
- How far from the target are we?
- As a percentage

**Example:**
```
Setpoint  Flow  Deviation  Deviation_%
100       100   0          0%
100       110   +10        +10%
100       95    -5         -5%
100       150   +50        +50%  (Way too high!)
```

**Why useful?** MFC should stay near setpoint. Large deviations are suspicious.

#### 3.5 Rate of Change

```python
df['flow_rate_of_change'] = df['flow_rate'].diff().rolling(window=5).mean()
```

**What is it?**
- Average change over the last 5 readings
- Detects if it's rising, falling, or stable

**Example:**
```
Time  Flow  Change  Rate_of_Change
1     100   0       0
2     102   +2      +2
3     104   +2      +2
4     106   +2      +2      (Consistent rise!)
5     108   +2      +2
```

**Why useful?** Drift shows consistent rising/falling trend

#### 3.6 Valve Deviation

```python
expected_valve = (df['flow_rate'] / df['setpoint']) * 100
df['valve_deviation'] = df['valve_position'] - expected_valve
```

**What is it?**
- If flow is 50% of setpoint, valve should be ~50% open
- Deviation = actual valve position - expected position

**Example:**
```
Flow  Setpoint  Expected_Valve  Actual_Valve  Deviation
50    100       50%             48%           -2%  (OK)
50    100       50%             90%           +40% (PROBLEM!)
```

**Why useful?** If the valve is wide open but flow is low, there's a blockage or leak!

---

### STEP 4: Machine Learning - Isolation Forest

#### What is Machine Learning?

Instead of writing rules like "if flow > 120, it's an anomaly," we show the computer examples of normal data and let it learn the patterns.

**Analogy:**
- Traditional programming: You tell a kid "apples are red and round"
- Machine learning: You show a kid 1000 apples, and they figure out what makes an apple

#### Why "Isolation Forest"?

The name comes from how it works:

**Core Idea:** Anomalies are rare and different, so they're easy to "isolate" from normal data.

**Tree Analogy:**
Imagine sorting people by asking yes/no questions:

```
                    All People
                        |
                Is height > 6ft?
                /              \
              Yes               No
           (rare)           (most people)
              |
     Is weight > 300lbs?
        /            \
      Yes            No
  (ANOMALY!)    (tall athletes)
```

**Key insight:** Anomalies need fewer questions to isolate!

#### How It Works (Technical)

```python
self.isolation_forest = IsolationForest(
    contamination=contamination,    # Expected % of anomalies
    random_state=42,                # For reproducibility
    n_estimators=100,               # Number of trees
    max_samples='auto',             # Samples per tree
    n_jobs=-1                       # Use all CPU cores
)
```

**Parameters explained:**

1. **contamination=0.05**
   - We expect 5% of data to be anomalous
   - Helps set the decision threshold

2. **n_estimators=100**
   - Build 100 different trees
   - More trees = more accurate but slower
   - Like asking 100 different experts

3. **random_state=42**
   - Makes results reproducible
   - Same random splits every time

4. **max_samples='auto'**
   - How many samples each tree sees
   - 'auto' = 256 samples per tree

#### Training Process

```python
X = df[self.feature_columns].values
X_scaled = self.scaler.fit_transform(X)
self.isolation_forest.fit(X_scaled)
```

**Step by step:**

1. **Extract features** - Get our 14 engineered features
   ```
   Sample 1: [100.5, 100.2, 0.3, 0.2, 0.1, 0.5, 0.5%, -0.1, 85.2, 0.3, 25.1, 25.0, 15.0, 15.0]
   Sample 2: [99.8, 100.0, 0.2, -0.7, 0.7, -0.2, -0.2%, -0.3, 84.9, -0.9, 25.0, 25.0, 15.1, 15.0]
   ```

2. **Scale features** - Make all features comparable
   ```
   Why? Temperature is 25, flow_rate is 100, std is 0.3
   Without scaling, big numbers dominate!

   After scaling (StandardScaler):
   - Each feature has mean=0, std=1
   - Now they're comparable: [0.2, -0.5, 1.3, ...]
   ```

3. **Fit the model** - Build 100 isolation trees
   ```
   Each tree randomly:
   - Picks features
   - Picks split points
   - Isolates anomalies
   ```

#### Making Predictions

```python
predictions = self.isolation_forest.predict(X_scaled)
anomaly_scores = -self.isolation_forest.score_samples(X_scaled)
```

**Outputs:**

1. **predictions**: Binary classification
   - -1 = Anomaly
   - +1 = Normal
   - We convert: 1 = Anomaly, 0 = Normal

2. **anomaly_scores**: Continuous score
   - Higher score = more anomalous
   - Range: typically 0.1 to 0.8
   - Like a "confidence" level

**How scoring works:**
```
Average path length to isolate this point in 100 trees

Normal point: Takes ~10 splits to isolate → Low score (0.15)
Anomaly: Takes ~3 splits to isolate → High score (0.65)
```

---

### STEP 5: Visualization

#### Plot 1: Flow Rate with Anomalies

```python
ax1.plot(time_index, df['flow_rate'], label='Flow Rate')
ax1.scatter(time_index[detected_anomalies],
           df['flow_rate'][detected_anomalies],
           color='red', label='Detected Anomaly')
```

**What you see:**
- Blue line: Actual flow rate over time
- Red dots: Points the algorithm flagged as anomalous
- Orange X's: True anomalies we injected (for comparison)

**How to read:**
- If red dots cover orange X's: Good detection!
- Red dots on normal data: False alarm
- Orange X's with no red dots: Missed detection

#### Plot 2: Anomaly Scores

```python
ax2.plot(time_index, scores, label='Anomaly Score')
ax2.axhline(y=threshold, color='red', linestyle='--')
```

**What you see:**
- Purple line: Anomaly score at each point (higher = more suspicious)
- Red dashed line: Decision threshold (95th percentile)
- Red shading: Points above threshold (classified as anomalies)

**How to read:**
- Flat low score: Normal, predictable data
- Sudden spike in score: Algorithm is suspicious
- Score above threshold: Classified as anomaly

#### Plot 3: Temperature & Pressure

**Why included?**
- Context for anomalies
- Sometimes anomalies correlate with environmental changes
- Example: Temperature spike might explain flow spike

#### Plot 4: Valve Position

**Why important?**
- Should track with flow rate
- If flow drops but valve stays high: Blockage!
- If flow high but valve low: Leak or calibration issue

---

## Understanding Machine Learning Concepts

### Supervised vs Unsupervised Learning

#### Supervised Learning
**What:** You have labeled data (this is normal, this is anomaly)
**Example:** Email spam filter - you marked emails as spam/not spam
**For anomaly detection:** Requires labeled anomalies (often don't have this!)

#### Unsupervised Learning (What we use!)
**What:** No labels, algorithm finds patterns itself
**Example:** Customer segmentation - group similar customers
**For anomaly detection:** Algorithm learns "normal" and flags anything unusual

**Isolation Forest is unsupervised!** It doesn't need labeled anomalies to train.

### Training vs Testing

#### Training Data (70%)
- Teach the algorithm what "normal" looks like
- Build the isolation trees
- Learn feature distributions

#### Testing Data (30%)
- New data the algorithm hasn't seen
- Evaluate performance
- See if it generalizes

**Why split?**
If you test on training data, it's like giving students the same questions they studied from!

### Confusion Matrix Explained

```
                    Predicted
                Normal  Anomaly
Actual  Normal    TN      FP
        Anomaly   FN      TP
```

**Four outcomes:**

1. **True Negative (TN)**: Said normal, was normal ✓
   - Most of the data (~2800 samples)
   - Boring but good!

2. **True Positive (TP)**: Said anomaly, was anomaly ✓
   - We want this! (~80 samples)
   - Caught the problem!

3. **False Positive (FP)**: Said anomaly, was normal ✗
   - False alarm (~100 samples)
   - Wastes time investigating

4. **False Negative (FN)**: Said normal, was anomaly ✗
   - DANGEROUS! (~85 samples)
   - Missed a real problem!

### Metrics Explained

#### Precision
```
Precision = TP / (TP + FP) = 45%
```
**Question:** Of the points I flagged as anomalies, how many were actually anomalies?
**Interpretation:** 45% of our alerts are real problems (55% are false alarms)

#### Recall
```
Recall = TP / (TP + FN) = 48%
```
**Question:** Of all the real anomalies, how many did I find?
**Interpretation:** We catch 48% of problems (miss 52%)

#### Accuracy
```
Accuracy = (TP + TN) / Total = 94%
```
**Question:** Overall, how often am I correct?
**Interpretation:** 94% correct! (But misleading because most data is normal)

**Trade-off:**
- Increase sensitivity → More recalls, more false positives
- Decrease sensitivity → Fewer false positives, miss more anomalies

---

## Interpreting Results

### Good Model Signs

1. **High accuracy (>90%)**: Overall correctness
2. **High recall for normal data (>95%)**: Doesn't cry wolf constantly
3. **Reasonable recall for anomalies (>40%)**: Catches problems
4. **Visualizations make sense**: Red dots appear where data looks weird

### When to Worry

1. **Very low precision (<20%)**: Too many false alarms
   - **Fix:** Increase contamination parameter or adjust threshold

2. **Very low recall (<20%)**: Missing too many anomalies
   - **Fix:** Decrease contamination parameter
   - **Or:** Add more discriminating features

3. **Anomalies look normal in plots**: Features aren't capturing the pattern
   - **Fix:** Engineer better features

### Real-World Considerations

#### Setting Alert Thresholds

You can adjust sensitivity:

```python
# More sensitive (more alerts)
detector.train_isolation_forest(df_train, contamination=0.10)

# Less sensitive (fewer alerts)
detector.train_isolation_forest(df_train, contamination=0.01)
```

**Business decision:**
- Safety-critical? → High sensitivity (better to over-alert)
- Cost of false alarms high? → Low sensitivity

#### Feature Importance

Some features matter more. You can check:

```python
# Get feature importances (requires additional code)
# More important features have more impact on decisions
```

**In our system:**
- `flow_diff` and `flow_diff_abs`: Catch spikes
- `flow_rolling_std`: Catch sensor failures (low std)
- `flow_rate_of_change`: Catch drift
- `setpoint_deviation`: Catch overall problems

---

## Practice Exercises

### Exercise 1: Parameter Tuning
Try different contamination values:
```python
detector.train_isolation_forest(df_train, contamination=0.01)  # Very strict
detector.train_isolation_forest(df_train, contamination=0.10)  # Very sensitive
```

**Question:** How do precision and recall change?

### Exercise 2: Feature Engineering
Add a new feature:
```python
df['flow_variance'] = df['flow_rate'].rolling(window=20).var()
```

**Question:** Does this improve detection?

### Exercise 3: Anomaly Analysis
Look at the CSV output and answer:
- What's the average anomaly score for normal data?
- What's the average for anomalies?
- What's the highest anomaly score that's actually normal?

### Exercise 4: Real Data Simulation
Modify the generator to simulate your specific MFC:
```python
df_normal = generator.generate_normal_data(
    setpoint=50.0,      # Your setpoint
    noise_level=1.0     # Your typical noise
)
```

---

## Next Steps

### 1. Try with Real Data
Replace synthetic generation with:
```python
df = pd.read_csv('your_mfc_data.csv')
```

### 2. Advanced Algorithms
- **LSTM Autoencoders**: Better for complex time patterns
- **One-Class SVM**: Alternative to Isolation Forest
- **Statistical methods**: ARIMA with residual analysis

### 3. Production Deployment
- Real-time monitoring
- Alert system integration
- Model retraining pipeline

### 4. Deep Dive Topics
- Cross-validation for robust evaluation
- Handling imbalanced data
- Online learning (updating model with new data)

---

## Key Takeaways

1. **Anomaly detection finds unusual patterns** in data without needing labeled examples

2. **Feature engineering is crucial** - transforming raw data into meaningful signals

3. **Isolation Forest works by** isolating outliers with fewer decision splits

4. **No model is perfect** - there's always a trade-off between false alarms and missed detections

5. **Visualization helps** understand what the algorithm is doing

6. **Domain knowledge matters** - understanding MFC behavior helps create better features

---

## Glossary

- **Anomaly**: Unusual data point that doesn't fit the normal pattern
- **Feature**: Numerical measurement derived from raw data
- **Training**: Teaching the algorithm using historical data
- **Testing**: Evaluating the algorithm on new data
- **Supervised Learning**: Learning from labeled examples
- **Unsupervised Learning**: Finding patterns without labels
- **Isolation Forest**: ML algorithm that isolates outliers
- **Contamination**: Expected percentage of anomalies
- **Precision**: Accuracy of positive predictions
- **Recall**: Percentage of positives found
- **False Positive**: Normal data flagged as anomaly (false alarm)
- **False Negative**: Anomaly missed by the algorithm (dangerous!)
- **Threshold**: Decision boundary for classification
- **Rolling Window**: Moving calculation over last N points
- **Standard Deviation**: Measure of variability
- **Scaling**: Normalizing features to comparable ranges

---

## Questions?

Common questions beginners ask:

**Q: Why not just use simple thresholds like "if flow > 120"?**
A: Anomalies are complex! Drift, sensor failures, and context-dependent issues need smarter detection.

**Q: How much training data do I need?**
A: Generally, at least 1000 samples of normal operation. More is better!

**Q: Can I use this for other sensors?**
A: Yes! The same principles apply. Just modify features for your domain.

**Q: Why 14 features specifically?**
A: Trial and error. You can add/remove features based on what works.

**Q: What if my real data has no anomalies for training?**
A: Perfect! Train on normal data only, then apply to new data.

**Q: How often should I retrain?**
A: Depends on process stability. Monthly or when process changes significantly.

---

**Congratulations!** You now understand the fundamentals of anomaly detection for time-series sensor data. Practice with the code, experiment with parameters, and you'll develop intuition for what works!
