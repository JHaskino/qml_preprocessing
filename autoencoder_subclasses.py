import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

from caetgorical_autoencoder import BaseAutoencoder, CategoricalEmbedder
import src.dataset_subclasses as ds

# Option A: One-Hot + Shallow Autoencoder
class TitanicSurvivalOneHotAutoencoder(ds.TitanicSurvivalScalerPreprocessor):
    def __init__(self):
        super().__init__()
        self.encoding_dim = 2
        self.hidden_dims = None  # one-layer AE
        self.epochs = 500
        self.learning_rate = 0.001
        self.batch_size = 32

    def process_dataset(self):
        X_train, X_test, y_train, y_test = super().process_dataset()
        # Separate categorical and numerical features based on dtype.
        categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
        numerical_cols = [col for col in X_train.columns if col not in categorical_cols]
        
        X_train_cat_oh, X_test_cat_oh = self.one_hot(X_train[categorical_cols], X_test[categorical_cols])
        input_dim = X_train_cat_oh.shape[1]
        autoencoder_model = BaseAutoencoder(input_dim=input_dim, encoding_dim=self.encoding_dim, hidden_dims=self.hidden_dims)
        autoencoder_model.learning_rate = self.learning_rate
        autoencoder_model.epochs = self.epochs
        trained_model = autoencoder_model.train_model(X_train_cat_oh, X_test_cat_oh)
        X_train_encoded_cat = autoencoder_model.encode_categorical_features(X_train_cat_oh, trained_model, embedding=False)
        X_test_encoded_cat = autoencoder_model.encode_categorical_features(X_test_cat_oh, trained_model, embedding=False)
        
        # Process numerical features.
        scaler = StandardScaler()
        X_train_num = scaler.fit_transform(X_train[numerical_cols])
        X_test_num = scaler.transform(X_test[numerical_cols])
        
        X_train_combined = autoencoder_model.combine_features(X_train_encoded_cat, X_train_num)
        X_test_combined = autoencoder_model.combine_features(X_test_encoded_cat, X_test_num)
        return X_train_combined, X_test_combined, y_train, y_test

# Option B: Embedding + Shallow Autoencoder
class TitanicSurvivalEmbeddingAutoencoder(ds.TitanicSurvivalScalerPreprocessor):
    def __init__(self):
        super().__init__()
        self.selected_features = ['Fare', 'Age', 'Sex', 'Title', 'Pclass', 'FamilySize']
        self.encoding_dim = 2
        self.hidden_dims = None  # shallow AE on top of embeddings
        self.epochs = 100
        self.learning_rate = 0.001
        self.batch_size = 64

    def process_dataset(self):
        X_train, X_test, y_train, y_test = super().process_dataset()
        categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
        numerical_cols = [col for col in X_train.columns if col not in categorical_cols]
        
        # Train the embedder on the categorical columns.
        cat_embedder = CategoricalEmbedder(X_train[categorical_cols])
        trained_embedder, X_train_cat_t, X_test_cat_t = cat_embedder.run(
            X_train[categorical_cols], X_test[categorical_cols],
            epochs=self.epochs, batch_size=self.batch_size, learning_rate=self.learning_rate
        )
        
        # Use the embedder to encode each categorical column as a scalar.
        # Here BaseAutoencoder.encode_categorical_features with embedding=True will
        # call the embedder's encode() method.
        X_train_encoded_cat = BaseAutoencoder(0, self.encoding_dim, self.hidden_dims) \
                                    .encode_categorical_features(X_train_cat_t, trained_embedder, embedding=True)
        X_test_encoded_cat = BaseAutoencoder(0, self.encoding_dim, self.hidden_dims) \
                                    .encode_categorical_features(X_test_cat_t, trained_embedder, embedding=True)
        
        # Process numerical features.
        scaler = StandardScaler()
        X_train_num = scaler.fit_transform(X_train[numerical_cols])
        X_test_num = scaler.transform(X_test[numerical_cols])
        
        X_train_combined = BaseAutoencoder(0, self.encoding_dim, self.hidden_dims) \
                                    .combine_features(X_train_encoded_cat, X_train_num)
        X_test_combined = BaseAutoencoder(0, self.encoding_dim, self.hidden_dims) \
                                    .combine_features(X_test_encoded_cat, X_test_num)
        return X_train_combined, X_test_combined, y_train, y_test

# Option C: Embedding + Deep Autoencoder
class TitanicSurvivalDeepEmbeddingAutoencoder(ds.TitanicSurvivalScalerPreprocessor):
    def __init__(self):
        super().__init__()
        self.encoding_dim = 2
        # For deep AE, we will use a two–layer hidden structure.
        self.hidden_dims = [64, 32]
        self.epochs = 200
        self.learning_rate = 0.001
        self.batch_size = 64

    def process_dataset(self):
        X_train, X_test, y_train, y_test = super().process_dataset()
        categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
        numerical_cols = [col for col in X_train.columns if col not in categorical_cols]
        
        # Train the embedder.
        cat_embedder = CategoricalEmbedder(X_train[categorical_cols])
        trained_embedder, X_train_cat_t, X_test_cat_t = cat_embedder.run(
            X_train[categorical_cols], X_test[categorical_cols],
            epochs=self.epochs, batch_size=self.batch_size, learning_rate=self.learning_rate
        )
        # Get the initial scalar embeddings.
        X_train_embedded = BaseAutoencoder(0, self.encoding_dim, None) \
                                .encode_categorical_features(X_train_cat_t, trained_embedder, embedding=True)
        X_test_embedded = BaseAutoencoder(0, self.encoding_dim, None) \
                                .encode_categorical_features(X_test_cat_t, trained_embedder, embedding=True)
        # Now compress further using a deep autoencoder.
        input_dim = X_train_embedded.shape[1]
        deep_ae = BaseAutoencoder(input_dim=input_dim, encoding_dim=self.encoding_dim, hidden_dims=self.hidden_dims)
        deep_ae.learning_rate = self.learning_rate
        deep_ae.epochs = self.epochs
        trained_deep_ae = deep_ae.train_model(X_train_embedded, X_train_embedded)
        X_train_encoded_cat = deep_ae.encode_categorical_features(X_train_embedded, trained_deep_ae, embedding=False)
        X_test_encoded_cat = deep_ae.encode_categorical_features(X_test_embedded, trained_deep_ae, embedding=False)
        
        # Process numerical features.
        scaler = StandardScaler()
        X_train_num = scaler.fit_transform(X_train[numerical_cols])
        X_test_num = scaler.transform(X_test[numerical_cols])
        
        X_train_combined = deep_ae.combine_features(X_train_encoded_cat, X_train_num)
        X_test_combined = deep_ae.combine_features(X_test_encoded_cat, X_test_num)
        return X_train_combined, X_test_combined, y_train, y_test

# =============================================================================
# Example main workflow (for testing purposes)
# =============================================================================
def main():
    # For example, you might want to choose one of the following:
    # Use Option A: One-Hot AE
    preprocessor = TitanicSurvivalOneHotAutoencoder()
    
    # Use Option B: Embedding AE
    # preprocessor = TitanicSurvivalEmbeddingAutoencoder()
    
    # Use Option C: Deep Embedding AE
    # preprocessor = TitanicSurvivalDeepEmbeddingAutoencoder()
    
    X_train_combined, X_test_combined, y_train, y_test = preprocessor.process_dataset()
    
    print("🔍 Final Combined Feature shape (train):", X_train_combined.shape)
    return X_train_combined, X_test_combined, y_train, y_test

if __name__ == '__main__':
    main()