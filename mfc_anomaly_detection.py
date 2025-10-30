"""
Mass Flow Controller Anomaly Detection System
Uses machine learning to detect various types of anomalies in MFC data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)


class MFCDataGenerator:
    """Generate synthetic mass flow controller data with realistic patterns."""

    def __init__(self, n_samples=10000, sampling_rate=1.0):
        """
        Args:
            n_samples: Number of data points to generate
            sampling_rate: Sampling rate in Hz (default: 1 Hz)
        """
        self.n_samples = n_samples
        self.sampling_rate = sampling_rate

    def generate_normal_data(self, setpoint=100.0, noise_level=0.5):
        """
        Generate normal MFC operation data.

        Args:
            setpoint: Target flow rate (sccm - standard cubic centimeters per minute)
            noise_level: Standard deviation of measurement noise
        """
        timestamps = pd.date_range(
            start=datetime.now(),
            periods=self.n_samples,
            freq=f'{int(1/self.sampling_rate)}s'
        )

        # Base flow with slight variations (realistic controller behavior)
        base_flow = setpoint + np.random.normal(0, noise_level, self.n_samples)

        # Add some periodic variations (simulating process dynamics)
        time_index = np.arange(self.n_samples)
        periodic_variation = 2 * np.sin(2 * np.pi * time_index / 500)

        # Add slight drift over time (normal wear/calibration drift)
        slow_drift = 0.5 * np.sin(2 * np.pi * time_index / 2000)

        flow_rate = base_flow + periodic_variation + slow_drift

        # Temperature (affects flow measurements)
        temperature = 25 + np.random.normal(0, 0.2, self.n_samples) + \
                     0.5 * np.sin(2 * np.pi * time_index / 1000)

        # Pressure (affects flow measurements)
        pressure = 15 + np.random.normal(0, 0.1, self.n_samples)

        # Valve position (0-100%)
        valve_position = (flow_rate / setpoint) * 100
        valve_position = np.clip(valve_position, 0, 100)

        df = pd.DataFrame({
            'timestamp': timestamps,
            'flow_rate': flow_rate,
            'setpoint': setpoint,
            'temperature': temperature,
            'pressure': pressure,
            'valve_position': valve_position,
            'anomaly': 0,  # 0 = normal
            'anomaly_type': 'normal'
        })

        return df

    def inject_anomalies(self, df, anomaly_ratio=0.05):
        """
        Inject various types of anomalies into the data.

        Args:
            df: DataFrame with normal data
            anomaly_ratio: Fraction of data to be anomalous
        """
        df = df.copy()
        n_anomalies = int(len(df) * anomaly_ratio)
        anomaly_types = ['spike', 'drift', 'sensor_failure', 'outlier']

        # Track which indices are already anomalous to prevent overlapping
        anomalous_indices = set()
        target_anomalies = int(len(df) * anomaly_ratio)
        attempts = 0
        max_attempts = target_anomalies * 3

        while len(anomalous_indices) < target_anomalies and attempts < max_attempts:
            attempts += 1
            idx = np.random.randint(0, len(df))
            anomaly_type = np.random.choice(anomaly_types)

            # Determine duration based on anomaly type
            if anomaly_type == 'spike':
                duration = np.random.randint(1, 10)
            elif anomaly_type == 'drift':
                duration = np.random.randint(20, 50)  # Reduced from 50-200
            elif anomaly_type == 'sensor_failure':
                duration = np.random.randint(10, 30)  # Reduced from 10-50
            elif anomaly_type == 'outlier':
                duration = 1

            end_idx = min(idx + duration, len(df) - 1)

            # Check if this range overlaps with existing anomalies
            proposed_indices = set(range(idx, end_idx + 1))
            if anomalous_indices.intersection(proposed_indices):
                continue  # Skip this anomaly, try another location

            # No overlap, inject the anomaly
            if anomaly_type == 'spike':
                # Sudden spike or drop
                spike_magnitude = np.random.choice([-1, 1]) * np.random.uniform(20, 50)
                df.loc[idx:end_idx, 'flow_rate'] += spike_magnitude
                df.loc[idx:end_idx, 'anomaly'] = 1
                df.loc[idx:end_idx, 'anomaly_type'] = 'spike'

            elif anomaly_type == 'drift':
                # Gradual drift
                drift_magnitude = np.random.uniform(10, 30)
                # .loc includes both endpoints, so length is end_idx - idx + 1
                actual_length = end_idx - idx + 1
                drift_profile = np.linspace(0, drift_magnitude, actual_length)
                df.loc[idx:end_idx, 'flow_rate'] += drift_profile
                df.loc[idx:end_idx, 'anomaly'] = 1
                df.loc[idx:end_idx, 'anomaly_type'] = 'drift'

            elif anomaly_type == 'sensor_failure':
                # Flatline or stuck value
                stuck_value = df.loc[idx, 'flow_rate']
                df.loc[idx:end_idx, 'flow_rate'] = stuck_value
                df.loc[idx:end_idx, 'anomaly'] = 1
                df.loc[idx:end_idx, 'anomaly_type'] = 'sensor_failure'

            elif anomaly_type == 'outlier':
                # Statistical outlier
                outlier_value = np.random.uniform(0, 200)
                df.loc[idx, 'flow_rate'] = outlier_value
                df.loc[idx, 'anomaly'] = 1
                df.loc[idx, 'anomaly_type'] = 'outlier'

            # Mark these indices as anomalous
            anomalous_indices.update(proposed_indices)

        return df


class MLAnomalyDetector:
    """Machine learning-based anomaly detector for MFC data."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.isolation_forest = None
        self.feature_columns = None

    def engineer_features(self, df):
        """
        Create features for anomaly detection.

        Args:
            df: DataFrame with raw MFC data
        """
        df = df.copy()

        # Statistical features
        df['flow_rolling_mean'] = df['flow_rate'].rolling(window=10, min_periods=1).mean()
        df['flow_rolling_std'] = df['flow_rate'].rolling(window=10, min_periods=1).std()
        df['flow_diff'] = df['flow_rate'].diff().fillna(0)
        df['flow_diff_abs'] = df['flow_diff'].abs()

        # Deviation from setpoint
        df['setpoint_deviation'] = df['flow_rate'] - df['setpoint']
        df['setpoint_deviation_pct'] = (df['setpoint_deviation'] / df['setpoint']) * 100

        # Rate of change
        df['flow_rate_of_change'] = df['flow_rate'].diff().rolling(window=5, min_periods=1).mean()

        # Valve position deviation (should track flow rate)
        expected_valve = (df['flow_rate'] / df['setpoint']) * 100
        df['valve_deviation'] = df['valve_position'] - expected_valve

        # Temperature and pressure features
        df['temp_rolling_mean'] = df['temperature'].rolling(window=10, min_periods=1).mean()
        df['pressure_rolling_mean'] = df['pressure'].rolling(window=10, min_periods=1).mean()

        # Fill any NaN values
        df = df.bfill().ffill()

        return df

    def train_isolation_forest(self, df, contamination=0.05):
        """
        Train Isolation Forest model.

        Args:
            df: DataFrame with engineered features
            contamination: Expected proportion of anomalies
        """
        # Select features for training
        self.feature_columns = [
            'flow_rate', 'flow_rolling_mean', 'flow_rolling_std',
            'flow_diff', 'flow_diff_abs', 'setpoint_deviation',
            'setpoint_deviation_pct', 'flow_rate_of_change',
            'valve_position', 'valve_deviation',
            'temperature', 'temp_rolling_mean',
            'pressure', 'pressure_rolling_mean'
        ]

        X = df[self.feature_columns].values

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto',
            n_jobs=-1
        )

        self.isolation_forest.fit(X_scaled)

        return self

    def predict(self, df):
        """
        Predict anomalies in the data.

        Args:
            df: DataFrame with engineered features
        """
        X = df[self.feature_columns].values
        X_scaled = self.scaler.transform(X)

        # Predict (-1 for anomaly, 1 for normal)
        predictions = self.isolation_forest.predict(X_scaled)

        # Convert to 0/1 (1 for anomaly, 0 for normal)
        anomaly_predictions = (predictions == -1).astype(int)

        # Get anomaly scores (lower is more anomalous)
        anomaly_scores = -self.isolation_forest.score_samples(X_scaled)

        return anomaly_predictions, anomaly_scores


class AnomalyVisualizer:
    """Visualize anomaly detection results."""

    @staticmethod
    def plot_detection_results(df, predictions, scores, title="Anomaly Detection Results"):
        """
        Create comprehensive visualization of detection results.

        Args:
            df: Original DataFrame with data
            predictions: Anomaly predictions (0/1)
            scores: Anomaly scores
            title: Plot title
        """
        fig, axes = plt.subplots(4, 1, figsize=(15, 12))

        # Plot 1: Flow rate with detected anomalies
        ax1 = axes[0]
        time_index = np.arange(len(df))
        ax1.plot(time_index, df['flow_rate'], label='Flow Rate', alpha=0.7, linewidth=0.8)
        ax1.plot(time_index, df['setpoint'], label='Setpoint', linestyle='--', alpha=0.5)

        # Highlight detected anomalies
        detected_anomalies = predictions == 1
        ax1.scatter(time_index[detected_anomalies],
                   df['flow_rate'][detected_anomalies],
                   color='red', s=20, label='Detected Anomaly', zorder=5, alpha=0.6)

        # Highlight true anomalies (if available)
        if 'anomaly' in df.columns:
            true_anomalies = df['anomaly'] == 1
            ax1.scatter(time_index[true_anomalies],
                       df['flow_rate'][true_anomalies],
                       color='orange', s=50, marker='x',
                       label='True Anomaly', zorder=4, alpha=0.8)

        ax1.set_ylabel('Flow Rate (sccm)')
        ax1.set_title(title)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

        # Plot 2: Anomaly scores
        ax2 = axes[1]
        ax2.plot(time_index, scores, label='Anomaly Score', color='purple', alpha=0.7)
        threshold = np.percentile(scores, 95)
        ax2.axhline(y=threshold, color='red', linestyle='--',
                   label=f'Threshold (95th percentile)', alpha=0.5)
        ax2.fill_between(time_index, scores, threshold,
                        where=(scores > threshold),
                        alpha=0.3, color='red', label='Anomalous Region')
        ax2.set_ylabel('Anomaly Score')
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)

        # Plot 3: Temperature and Pressure
        ax3 = axes[2]
        ax3_twin = ax3.twinx()
        ax3.plot(time_index, df['temperature'], label='Temperature (°C)',
                color='blue', alpha=0.7)
        ax3_twin.plot(time_index, df['pressure'], label='Pressure (PSI)',
                     color='green', alpha=0.7)
        ax3.set_ylabel('Temperature (°C)', color='blue')
        ax3_twin.set_ylabel('Pressure (PSI)', color='green')
        ax3.legend(loc='upper left')
        ax3_twin.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)

        # Plot 4: Valve Position
        ax4 = axes[3]
        ax4.plot(time_index, df['valve_position'], label='Valve Position (%)',
                color='brown', alpha=0.7)
        ax4.scatter(time_index[detected_anomalies],
                   df['valve_position'][detected_anomalies],
                   color='red', s=20, label='Detected Anomaly', zorder=5, alpha=0.6)
        ax4.set_ylabel('Valve Position (%)')
        ax4.set_xlabel('Time (samples)')
        ax4.legend(loc='upper right')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred):
        """Plot confusion matrix for anomaly detection."""
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'])
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        ax.set_title('Confusion Matrix - Anomaly Detection')

        return fig

    @staticmethod
    def plot_anomaly_types_distribution(df):
        """Plot distribution of detected anomaly types."""
        if 'anomaly_type' not in df.columns:
            return None

        anomaly_data = df[df['anomaly'] == 1]
        type_counts = anomaly_data['anomaly_type'].value_counts()

        fig, ax = plt.subplots(figsize=(10, 6))
        type_counts.plot(kind='bar', ax=ax, color='coral')
        ax.set_title('Distribution of Anomaly Types in Dataset')
        ax.set_xlabel('Anomaly Type')
        ax.set_ylabel('Count')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45, ha='right')

        return fig


def main():
    """Main execution function."""
    print("=" * 70)
    print("Mass Flow Controller Anomaly Detection System")
    print("=" * 70)

    # Step 1: Generate synthetic data
    print("\n[1/4] Generating synthetic MFC data...")
    generator = MFCDataGenerator(n_samples=10000, sampling_rate=1.0)
    df_normal = generator.generate_normal_data(setpoint=100.0, noise_level=0.5)

    # Inject anomalies
    print("[2/4] Injecting anomalies into the data...")
    df = generator.inject_anomalies(df_normal, anomaly_ratio=0.05)

    print(f"   Total samples: {len(df)}")
    print(f"   Normal samples: {(df['anomaly'] == 0).sum()}")
    print(f"   Anomalous samples: {(df['anomaly'] == 1).sum()}")
    print(f"   Anomaly ratio: {(df['anomaly'] == 1).sum() / len(df):.2%}")

    # Display anomaly type breakdown
    anomaly_counts = df[df['anomaly'] == 1]['anomaly_type'].value_counts()
    print("\n   Anomaly type breakdown:")
    for anom_type, count in anomaly_counts.items():
        print(f"      {anom_type}: {count}")

    # Step 2: Train ML model
    print("\n[3/4] Training machine learning model...")
    detector = MLAnomalyDetector()

    # Engineer features
    df_features = detector.engineer_features(df)

    # Train on a subset (simulating training on mostly normal data)
    # In practice, you'd train on historical normal data
    train_size = int(0.7 * len(df_features))
    df_train = df_features.iloc[:train_size]
    df_test = df_features.iloc[train_size:]

    detector.train_isolation_forest(df_train, contamination=0.05)
    print("   Model trained successfully!")

    # Step 3: Predict anomalies
    print("\n[4/4] Detecting anomalies...")
    predictions, scores = detector.predict(df_test)

    # Evaluate performance
    y_true = df_test['anomaly'].values
    y_pred = predictions

    print("\n" + "=" * 70)
    print("DETECTION PERFORMANCE")
    print("=" * 70)
    print(classification_report(y_true, y_pred,
                               target_names=['Normal', 'Anomaly']))

    # Step 4: Visualize results
    print("\nGenerating visualizations...")

    # Plot anomaly type distribution
    fig1 = AnomalyVisualizer.plot_anomaly_types_distribution(df)
    if fig1:
        plt.savefig('anomaly_types_distribution.png', dpi=150, bbox_inches='tight')
        print("   Saved: anomaly_types_distribution.png")

    # Plot detection results
    fig2 = AnomalyVisualizer.plot_detection_results(
        df_test, predictions, scores,
        title="MFC Anomaly Detection Results (Test Set)"
    )
    plt.savefig('detection_results.png', dpi=150, bbox_inches='tight')
    print("   Saved: detection_results.png")

    # Plot confusion matrix
    fig3 = AnomalyVisualizer.plot_confusion_matrix(y_true, y_pred)
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("   Saved: confusion_matrix.png")

    # Save data to CSV
    df_test_results = df_test.copy()
    df_test_results['predicted_anomaly'] = predictions
    df_test_results['anomaly_score'] = scores
    df_test_results.to_csv('mfc_data_with_predictions.csv', index=False)
    print("   Saved: mfc_data_with_predictions.csv")

    print("\n" + "=" * 70)
    print("Analysis complete! Check the generated files for detailed results.")
    print("=" * 70)

    # Uncomment the line below to display plots interactively
    # plt.show()


if __name__ == "__main__":
    main()
