# Mass Flow Controller Anomaly Detection System

A comprehensive machine learning system for detecting anomalies in mass flow controller (MFC) data using Isolation Forest algorithm.

## Overview

This system generates synthetic MFC data, injects various types of anomalies, and uses machine learning to detect them. It's designed to identify:

- **Sudden spikes/drops**: Abrupt changes in flow rate
- **Drift patterns**: Gradual deviation from expected baseline
- **Sensor failures**: Flatlines, stuck values, or out-of-range readings
- **Statistical outliers**: Values significantly deviating from normal distribution

## Features

- Synthetic data generation with realistic MFC behavior patterns
- Multiple anomaly types injection without overlap
- Feature engineering for time-series anomaly detection
- Isolation Forest ML model for unsupervised anomaly detection
- Comprehensive visualization and performance metrics
- Export to CSV for further analysis

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Simply run the main script:

```bash
python mfc_anomaly_detection.py
```

This will:
1. Generate 10,000 samples of synthetic MFC data
2. Inject ~5% anomalies of various types
3. Train an Isolation Forest model
4. Detect anomalies and evaluate performance
5. Generate visualizations and save results

### Output Files

The system generates the following files:

1. **anomaly_types_distribution.png**: Bar chart showing the breakdown of injected anomaly types
2. **detection_results.png**: Multi-panel plot showing:
   - Flow rate with detected and true anomalies
   - Anomaly scores over time
   - Temperature and pressure trends
   - Valve position with anomalies
3. **confusion_matrix.png**: Visual representation of detection performance
4. **mfc_data_with_predictions.csv**: Complete dataset with predictions and scores

## Performance

Recent run performance metrics:
- **Overall Accuracy**: 94%
- **Normal Detection**: 97% precision, 97% recall
- **Anomaly Detection**: 45% precision, 48% recall

The model correctly identifies most normal behavior and catches approximately half of all anomalies, which is good for unsupervised learning.

## Customization

### Adjust Data Generation

Modify the `MFCDataGenerator` parameters in `main()`:

```python
generator = MFCDataGenerator(n_samples=10000, sampling_rate=1.0)
df_normal = generator.generate_normal_data(setpoint=100.0, noise_level=0.5)
```

### Change Anomaly Ratio

Adjust the anomaly injection ratio:

```python
df = generator.inject_anomalies(df_normal, anomaly_ratio=0.05)  # 5% anomalies
```

### Model Parameters

Tune the Isolation Forest model:

```python
detector.train_isolation_forest(df_train, contamination=0.05)
```

The `contamination` parameter should match your expected anomaly ratio.

## Architecture

### Data Generation (`MFCDataGenerator`)

Generates realistic MFC data with:
- Flow rate with normal variations
- Periodic oscillations (process dynamics)
- Slow drift (calibration drift)
- Temperature and pressure readings
- Valve position feedback

### Feature Engineering (`MLAnomalyDetector`)

Creates 14 features for detection:
- Statistical features (rolling mean, std)
- First-order differences
- Deviation from setpoint
- Rate of change
- Valve position deviation
- Environmental factors

### Anomaly Detection

Uses Isolation Forest algorithm:
- Unsupervised learning approach
- Identifies outliers in high-dimensional feature space
- Fast training and prediction
- Works well with imbalanced data

## Understanding the Results

### Anomaly Score
- Higher score = more anomalous
- The 95th percentile is used as a threshold
- Scores are relative to the training data distribution

### Confusion Matrix
- **True Positives**: Correctly identified anomalies
- **False Positives**: Normal data flagged as anomalous
- **True Negatives**: Correctly identified normal data
- **False Negatives**: Missed anomalies

### Visualizations

1. **Flow Rate Plot**: Shows the actual flow rate with both detected and true anomalies highlighted
2. **Anomaly Scores**: Continuous score showing how anomalous each point is
3. **Environmental Factors**: Temperature and pressure context
4. **Valve Position**: Control feedback that should correlate with flow rate

## Real-World Application

To use this system with real MFC data:

1. **Load your data** instead of generating synthetic data:
   ```python
   df = pd.read_csv('your_mfc_data.csv')
   ```

2. **Train on normal data** (without anomaly injection):
   ```python
   detector = MLAnomalyDetector()
   df_features = detector.engineer_features(df_normal_historical)
   detector.train_isolation_forest(df_features, contamination=0.01)
   ```

3. **Predict on new data**:
   ```python
   df_new_features = detector.engineer_features(df_new)
   predictions, scores = detector.predict(df_new_features)
   ```

## Advanced Usage

### Adjusting Sensitivity

Increase sensitivity (more detections, more false positives):
```python
contamination = 0.10  # Expect 10% anomalies
```

Decrease sensitivity (fewer false positives, may miss anomalies):
```python
contamination = 0.01  # Expect 1% anomalies
```

### Adding Custom Features

Extend the `engineer_features()` method:
```python
def engineer_features(self, df):
    df = super().engineer_features(df)
    # Add your custom features
    df['custom_feature'] = ...
    return df
```

## Troubleshooting

**Poor detection performance?**
- Check if contamination parameter matches actual anomaly ratio
- Increase the number of training samples
- Add domain-specific features

**Training takes too long?**
- Reduce n_samples
- Reduce n_estimators in Isolation Forest
- Use fewer features

**Want to display plots?**
- Uncomment `plt.show()` at the end of `main()`

## License

This is a demonstration system. Adapt and modify as needed for your use case.

## Author

Created for mass flow controller anomaly detection applications.
