import numpy as np
import os
import pandas as pd
import json
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from pyod.models.copod import COPOD
from pyod.models.sod import SOD               # Subspace Outlier Detection
from pyod.models.mcd import MCD               # Robust Covariance (Minimum Covariance Determinant)
from pyod.models.hbos import HBOS             # Histogram-based
from pyod.models.deep_svdd import DeepSVDD

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# ---------- Autoencoder Definition ----------
class Autoencoder(nn.Module):
    def __init__(self, input_dim=2400, latent_dim=128):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, latent_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon


def train_autoencoder(X_train, input_dim, n_epochs=20, batch_size=32, lr=1e-3, device="cpu"):
    model = Autoencoder(input_dim=input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(n_epochs):
        total_loss = 0
        for batch, in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"AE Epoch {epoch+1}/{n_epochs}, Loss: {total_loss/len(loader):.4f}")
    return model


def anomaly_detection_segments(segments, random_state=42, test_size=0.3, device="cpu"):
    """
    Train anomaly detection models (shallow + AE) on normal segments (label=0)
    and test on unseen normal + anomaly segments.

    Each segment is treated as one datapoint (300x8 -> flattened to 2400 features).
    """
    X_list, y_list = [], []

    for df in segments:
        df = df.drop(columns=["vehicle_id"], errors="ignore")
        label = df["label"].iloc[0]
        y_list.append(label)
        X_flat = df.drop(columns=["label"]).values.flatten()
        X_list.append(X_flat)

    X = np.vstack(X_list)
    y = np.array(y_list)

    X_normals, y_normals = X[y == 0], y[y == 0]
    X_anoms, y_anoms = X[y == 1], y[y == 1]

    X_train, X_normals_test, y_train, y_normals_test = train_test_split(
        X_normals, y_normals, test_size=test_size, random_state=random_state
    )

    X_test = np.vstack([X_normals_test, X_anoms])
    y_test = np.concatenate([y_normals_test, y_anoms])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # --- KMeans Distance ---
    kmeans = KMeans(n_clusters=1, random_state=random_state)
    kmeans.fit(X_train_scaled)
    _, dists = pairwise_distances_argmin_min(X_test_scaled, kmeans.cluster_centers_)
    km_threshold = np.percentile(
        pairwise_distances_argmin_min(X_train_scaled, kmeans.cluster_centers_)[1],
        95
    )
    km_preds = (dists > km_threshold).astype(int)
    results["KMeansDistance"] = classification_report(y_test, km_preds, output_dict=True)

    # --- Isolation Forest ---
    iso = IsolationForest(contamination="auto", random_state=random_state)
    iso.fit(X_train_scaled)
    iso_preds = np.where(iso.predict(X_test_scaled) == -1, 1, 0)
    results["IsolationForest"] = classification_report(y_test, iso_preds, output_dict=True)

    # --- One-Class SVM ---
    svm = OneClassSVM(nu=0.05, kernel="rbf", gamma="scale")
    svm.fit(X_train_scaled)
    svm_preds = np.where(svm.predict(X_test_scaled) == -1, 1, 0)
    results["OneClassSVM"] = classification_report(y_test, svm_preds, output_dict=True)

    # --- Local Outlier Factor ---
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.05)
    lof.fit(X_train_scaled)
    lof_preds = np.where(lof.predict(X_test_scaled) == -1, 1, 0)
    results["LocalOutlierFactor"] = classification_report(y_test, lof_preds, output_dict=True)

    # --- Autoencoder ---
    input_dim = X_train_scaled.shape[1]
    ae_model = train_autoencoder(X_train_scaled, input_dim=input_dim, device=device)

    ae_model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
        recon = ae_model(X_test_tensor).cpu().numpy()
    recon_error = np.mean((X_test_scaled - recon) ** 2, axis=1)

    # threshold = 95th percentile of train error
    with torch.no_grad():
        X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
        recon_train = ae_model(X_train_tensor).cpu().numpy()
    train_error = np.mean((X_train_scaled - recon_train) ** 2, axis=1)
    threshold = np.percentile(train_error, 95)

    ae_preds = (recon_error > threshold).astype(int)
    results["Autoencoder"] = classification_report(y_test, ae_preds, output_dict=True)

    # --- COPOD ---
    copod = COPOD()
    copod.fit(X_train_scaled)
    copod_preds = copod.predict(X_test_scaled)  # 1 = outlier
    results["COPOD"] = classification_report(y_test, copod_preds, output_dict=True)

    # --- Histogram-based Outlier Score ---
    hbos = HBOS()
    hbos.fit(X_train_scaled)
    hbos_preds = hbos.predict(X_test_scaled)
    results["HBOS"] = classification_report(y_test, hbos_preds, output_dict=True)

    # --- Subspace Outlier Detection ---
    sod = SOD()
    sod.fit(X_train_scaled)
    sod_preds = sod.predict(X_test_scaled)
    results["SOD"] = classification_report(y_test, sod_preds, output_dict=True)



    # --- Deep SVDD ---
    deep_svdd = DeepSVDD(
        n_features=X_train_scaled.shape[1],
        hidden_neurons=[64, 32],
        epochs=30,
        batch_size=32,
        verbose=0,
        random_state=random_state
    )
    deep_svdd.fit(X_train_scaled)
    deep_svdd_preds = deep_svdd.predict(X_test_scaled)
    results["DeepSVDD"] = classification_report(y_test, deep_svdd_preds, output_dict=True)

    return results



final_results = {}
path = 'anonymized_data'
for vehicle_id in os.listdir(path):
    file_path = os.path.join(path, vehicle_id)
    with open(file_path, 'rb') as f:
        data = pd.read_pickle(f)

    final_results[vehicle_id]= anomaly_detection_segments(data)

# Save
with open("results.json", "w") as f:
    json.dump(final_results, f, indent=4)