"""Scaled feature imputation, PCA fitting and serializable transforms."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def fit_feature_transforms(features, random_state=42):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(features)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)
    components = min(2, scaled.shape[0], scaled.shape[1])
    pca = PCA(n_components=components, random_state=random_state)
    projected = pca.fit_transform(scaled)
    if projected.shape[1] == 1:
        projected = np.column_stack([projected[:, 0], np.zeros(projected.shape[0])])
    return imputer, scaler, pca, imputed, scaled, projected


def transform_features(features, imputer, scaler, pca):
    scaled = scaler.transform(imputer.transform(features))
    return scaled, pca.transform(scaled)
