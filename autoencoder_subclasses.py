import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

import src.dataset_subclasses as ds

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd


class BaseAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim, hidden_dims=None):
        super().__init__()
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims

        if hidden_dims is None or len(hidden_dims) == 0:
            # Simple autoencoder
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, encoding_dim)
            )
            self.decoder = nn.Sequential(
                nn.Linear(encoding_dim, input_dim),
                nn.Sigmoid()
            )
        else:
            # Deep autoencoder
            encoder_layers = []
            prev_dim = input_dim
            for h in hidden_dims:
                encoder_layers.append(nn.Linear(prev_dim, h))
                encoder_layers.append(nn.ReLU())
                prev_dim = h
            # Final encoder layer; no activation
            encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
            self.encoder = nn.Sequential(*encoder_layers)
            
            # Build decoder as mirror of encoder
            decoder_layers = []
            prev_dim = encoding_dim
            for h in reversed(hidden_dims):
                decoder_layers.append(nn.Linear(prev_dim, h))
                decoder_layers.append(nn.ReLU())
                prev_dim = h
            decoder_layers.append(nn.Linear(prev_dim, input_dim))
            decoder_layers.append(nn.Sigmoid())
            self.decoder = nn.Sequential(*decoder_layers)
            
        # Attributes for training parameters – to be set externally
        self.learning_rate = 0.001  
        self.epochs = 100
        self.batch_size = 64

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        return self.encoder(x)
    
    def train_model(self, X_train, X_val):
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

        train_tensor = torch.tensor(X_train, dtype=torch.float32)
        val_tensor = torch.tensor(X_val, dtype=torch.float32)

        train_tensor = (train_tensor - train_tensor.min()) / (train_tensor.max() - train_tensor.min())
        val_tensor = (val_tensor - val_tensor.min()) / (val_tensor.max() - val_tensor.min())

        for epoch in range(self.epochs):
            self.train()
            idx = np.random.permutation(len(train_tensor))
            for i in range(0, len(train_tensor), self.batch_size):
                batch_idx = idx[i:i+self.batch_size]
                batch = train_tensor[batch_idx]
                optimizer.zero_grad()
                outputs = self(batch)
                loss = criterion(outputs, batch)
                loss.backward()
                optimizer.step()
            if (epoch + 1) % 100 == 0 or epoch == 0:
                self.eval()
                with torch.no_grad():
                    val_loss = criterion(self(val_tensor), val_tensor)
                print(f"Epoch {epoch+1}/{self.epochs}, Val Loss: {val_loss.item():.4f}")
        return self
    
    def encode_categorical_features(self, X_cat, trained_model, embedding=False):
        if not embedding:
            # one-hot branch expects float input
            with torch.no_grad():
                X_encoded = trained_model.encode(torch.tensor(X_cat, dtype=torch.float32)).numpy()
        else:
            # embedding branch: X_cat is a dict keyed by column names.
            with torch.no_grad():
                X_encoded_dict = trained_model.encode(X_cat)
                # Concatenate the per-column scalar embeddings along axis=1.
                X_encoded = np.concatenate([X_encoded_dict[col].cpu().numpy() for col in sorted(X_encoded_dict.keys())], axis=1)
        return X_encoded

    def combine_features(self, X_encoded_cat, X_num):
        return np.concatenate([X_encoded_cat, X_num], axis=1)


def one_hot(X_train_cat, X_test_cat):
    oh_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    return oh_encoder.fit_transform(X_train_cat), oh_encoder.transform(X_test_cat)



# Single–column model: learns a scalar embedding and decodes it.
class SingleColumnAutoencoder(nn.Module):
    def __init__(self, num_categories):
        super(SingleColumnAutoencoder, self).__init__()
        self.embedding = nn.Embedding(num_categories, 1)  # One-dimensional embedding
        self.decoder = nn.Linear(1, num_categories)
        self.sigmoid = nn.Sigmoid()  # Add sigmoid activation
    
    def forward(self, x):
        emb = self.embedding(x)
        # Normalize embedding values to [0,1] using sigmoid
        emb_normalized = self.sigmoid(emb)
        logits = self.decoder(emb_normalized)
        return emb_normalized, logits

    def encode(self, x):
        # Simply return the embedding (used as the latent feature).
        return self.embedding(x)


# Multi–column embedder: builds one autoencoder per categorical column.
class CategoricalEmbedder(nn.Module):
    def __init__(self, X_train_cat):
        """
        X_train_cat: a DataFrame where each column has dtype 'category'
        """
        super(CategoricalEmbedder, self).__init__()
        self.models = nn.ModuleDict({
            col: SingleColumnAutoencoder(len(X_train_cat[col].cat.categories))
            for col in X_train_cat.columns
        })

    def forward(self, x):
        embeddings, logits = {}, {}
        for col, model in self.models.items():
            # Make sure input tensor is squeezed to shape [batch_size]
            col_input = x[col].squeeze(-1)
            emb, logit = model(col_input)
            embeddings[col] = emb
            logits[col] = logit
        return embeddings, logits

    def encode(self, X_cat):
        self.eval()
        encoded = {}
        with torch.no_grad():
            for col, model in self.models.items():
                # Squeeze to shape [num_samples]
                encoded[col] = model.encode(X_cat[col].squeeze(-1))
        return encoded

    def train_embedder(self, X_train_cat, epochs=100, batch_size=64, learning_rate=0.001):
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        # All columns should have same number of samples.
        num_samples = next(iter(X_train_cat.values())).shape[0]
        num_batches = int(np.ceil(num_samples / batch_size))
        for epoch in range(epochs):
            self.train()
            epoch_loss = {col: 0.0 for col in X_train_cat.keys()}
            epoch_acc = {col: 0.0 for col in X_train_cat.keys()}
            indices = np.random.permutation(num_samples)
            for i in range(0, num_samples, batch_size):
                batch_idx = indices[i:i+batch_size]
                batch = {col: tensor[batch_idx] for col, tensor in X_train_cat.items()}
                optimizer.zero_grad()
                _, logits = self.forward(batch)
                loss_total = 0.0
                for col in X_train_cat.keys():
                    target = batch[col].squeeze(-1)
                    loss = criterion(logits[col], target)
                    loss_total += loss
                    epoch_loss[col] += loss.item()
                    preds = torch.argmax(logits[col], dim=1)
                    correct = (preds == target).sum().item()
                    epoch_acc[col] += correct / target.size(0)
                loss_total.backward()
                optimizer.step()
            print(f"Embedding Epoch {epoch+1}/{epochs}")
            for col in X_train_cat.keys():
                avg_loss = epoch_loss[col] / num_batches
                avg_acc = epoch_acc[col] / num_batches
                print(f"  Feature '{col}': Loss = {avg_loss:.4f}, Accuracy = {avg_acc*100:.2f}%")
        return self

    def run(self, X_train_cat, X_test_cat, epochs=100, batch_size=64, learning_rate=0.001):
        # Convert each categorical column to tensor of shape [num_samples, 1]
        X_train_tensors = {}
        X_test_tensors = {}
        for col in X_train_cat.columns:
            X_train_tensors[col] = torch.tensor(X_train_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
            X_test_tensors[col] = torch.tensor(X_test_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
        self.train_embedder(X_train_tensors, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
        return self, X_train_tensors, X_test_tensors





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
        
        # # Process numerical features.
        # scaler = StandardScaler()
        # X_train_num = scaler.fit_transform(X_train[numerical_cols])
        # X_test_num = scaler.transform(X_test[numerical_cols])
        
        X_train_combined = autoencoder_model.combine_features(X_train_encoded_cat, X_train[numerical_cols])
        X_test_combined = autoencoder_model.combine_features(X_test_encoded_cat, X_test[numerical_cols])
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
        
        # # Process numerical features.
        # scaler = StandardScaler()
        # X_train_num = scaler.fit_transform(X_train[numerical_cols])
        # X_test_num = scaler.transform(X_test[numerical_cols])
        
        X_train_combined = BaseAutoencoder(0, self.encoding_dim, self.hidden_dims) \
                                    .combine_features(X_train_encoded_cat, X_train[numerical_cols])
        X_test_combined = BaseAutoencoder(0, self.encoding_dim, self.hidden_dims) \
                                    .combine_features(X_test_encoded_cat, X_test[numerical_cols])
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
        
        # # Process numerical features.
        # scaler = StandardScaler()
        # X_train_num = scaler.fit_transform(X_train[numerical_cols])
        # X_test_num = scaler.transform(X_test[numerical_cols])
        
        X_train_combined = deep_ae.combine_features(X_train_encoded_cat, X_train[numerical_cols])
        X_test_combined = deep_ae.combine_features(X_test_encoded_cat, X_test[numerical_cols])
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