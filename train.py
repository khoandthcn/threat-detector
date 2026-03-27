"""
ML-Based Network Threat Detector
Training script using Random Forest + Isolation Forest ensemble
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import argparse
import os

FEATURES = [
    'duration', 'protocol_type', 'service', 'flag',
    'src_bytes', 'dst_bytes', 'land', 'wrong_fragment',
    'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted',
    'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label'
]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, names=FEATURES)
    return df


def preprocess(df: pd.DataFrame):
    df = df.copy()
    df['label'] = (df['label'] != 'normal').astype(int)

    cat_cols = ['protocol_type', 'service', 'flag']
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    X = df.drop('label', axis=1)
    y = df['label']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler


def train(dataset_path: str, output_dir: str = 'models'):
    print(f"[*] Loading dataset from {dataset_path}...")
    df = load_data(dataset_path)

    print("[*] Preprocessing...")
    X, y, scaler = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("[*] Training Random Forest classifier...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    print("[*] Training Isolation Forest for anomaly detection...")
    iso = IsolationForest(contamination=0.1, random_state=42)
    iso.fit(X_train)

    print("\n[*] Evaluation:")
    y_pred = rf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Threat']))

    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(rf, f'{output_dir}/rf_model.pkl')
    joblib.dump(iso, f'{output_dir}/iso_model.pkl')
    joblib.dump(scaler, f'{output_dir}/scaler.pkl')
    print(f"\n[✓] Models saved to {output_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', default='models')
    args = parser.parse_args()
    train(args.dataset, args.output)
