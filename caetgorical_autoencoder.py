import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

# =============================================================================
# Base Autoencoder for tabular features (works on one-hot encoded data)
# =============================================================================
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
        """
        Given categorical training data and a trained model, returns
        the latent encoded version for each sample.
          - X_cat is either an np.array (if using one-hot) or a dict
            mapping column names to arrays (if using embedding).
          - If embedding==False, we assume X_cat is float (one-hot) and
            simply cast and pass through trained_model.encode().
          - If embedding==True, we assume that X_cat is a dict of integer
            arrays (or tensors) and that trained_model is an instance of a 
            categorical embedder which provides an encode(x) method.
        """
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
        """
        Concatenates the categorical encoded features with the numerical features.
          - X_encoded_cat is an array of shape [num_samples, c]
          - X_num is an array of shape [num_samples, n]
        """
        return np.concatenate([X_encoded_cat, X_num], axis=1)


# =============================================================================
# One-hot encoding helper
# =============================================================================
def one_hot(X_train_cat, X_test_cat):
    oh_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    return oh_encoder.fit_transform(X_train_cat), oh_encoder.transform(X_test_cat)


# =============================================================================
# Categorical Embedding – each categorical variable is encoded as a scalar.
# =============================================================================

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
        """
        x: a dict mapping column names to tensors of shape [batch_size, 1]
        Returns:
            embeddings: dict mapping column name to tensor [batch_size, 1]
            logits: dict mapping column name to tensor [batch_size, num_categories]
        """
        embeddings, logits = {}, {}
        for col, model in self.models.items():
            # Make sure input tensor is squeezed to shape [batch_size]
            col_input = x[col].squeeze(-1)
            emb, logit = model(col_input)
            embeddings[col] = emb
            logits[col] = logit
        return embeddings, logits

    def encode(self, X_cat):
        """
        X_cat: a dict mapping column names to tensors of shape [num_samples, 1] (dtype: long)
        Returns a dict of embeddings (each of shape [num_samples, 1])
        """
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
        """
        X_train_cat and X_test_cat: DataFrames with dtype 'category' for each column.
        This method converts each column to codes (torch.long tensors), trains the embedder,
        and returns the trained model.
        """
        # Convert each categorical column to tensor of shape [num_samples, 1]
        X_train_tensors = {}
        X_test_tensors = {}
        for col in X_train_cat.columns:
            X_train_tensors[col] = torch.tensor(X_train_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
            X_test_tensors[col] = torch.tensor(X_test_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
        self.train_embedder(X_train_tensors, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
        return self, X_train_tensors, X_test_tensors

