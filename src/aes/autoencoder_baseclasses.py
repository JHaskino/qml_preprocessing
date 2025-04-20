import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from src.transform_utils import MinMaxScaleTransform, StandardScaleTransform, OneHotTransform


class BaseAutoencoder(nn.Module):
    def __init__(self,
                encoding_dim: int = 2,
                hidden_dims: list[int] | None = None,
                lr: float = 1e-3,
                epochs: int = 100,
                batch_size: int = 64):
        super().__init__()
        self.input_dim = None  # Will be set in run()
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims or []
        self.learning_rate = lr
        self.epochs = epochs
        self.batch_size = batch_size

    def build_model(self):
        if self.hidden_dims is None or len(self.hidden_dims) == 0:
            # Simple autoencoder
            self.encoder = nn.Sequential(
                nn.Linear(self.input_dim, self.encoding_dim)
            )
            self.decoder = nn.Sequential(
                nn.Linear(self.encoding_dim, self.input_dim),
                nn.Sigmoid()
            )
        else:
            # Deep autoencoder
            encoder_layers = []
            prev_dim = self.input_dim
            for h in self.hidden_dims:
                encoder_layers.append(nn.Linear(prev_dim, h))
                encoder_layers.append(nn.ReLU())
                prev_dim = h
            # Final encoder layer; no activation
            encoder_layers.append(nn.Linear(prev_dim, self.encoding_dim))
            self.encoder = nn.Sequential(*encoder_layers)
            
            # Build decoder as mirror of encoder
            decoder_layers = []
            prev_dim = self.encoding_dim
            for h in reversed(self.hidden_dims):
                decoder_layers.append(nn.Linear(prev_dim, h))
                decoder_layers.append(nn.ReLU())
                prev_dim = h
            decoder_layers.append(nn.Linear(prev_dim, self.input_dim))
            decoder_layers.append(nn.Sigmoid())
            self.decoder = nn.Sequential(*decoder_layers)
            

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

        train_min = train_tensor.min(dim=0, keepdim=True).values
        train_max = train_tensor.max(dim=0, keepdim=True).values
        train_range = train_max - train_min
        train_range[train_range == 0] = 1  # prevent division by zero
        train_tensor = (train_tensor - train_min) / train_range

        val_min = val_tensor.min(dim=0, keepdim=True).values
        val_max = val_tensor.max(dim=0, keepdim=True).values
        val_range = val_max - val_min
        val_range[val_range == 0] = 1
        val_tensor = (val_tensor - val_min) / val_range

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
    
    def encode_categorical_features(self, X_train, X_test, trained_model, embedding=False):
        """Encode both training and test categorical features.
        
        Args:
            X_train: Training data
            X_test: Test data
            trained_model: The trained autoencoder model
            embedding: Whether to use embedding mode for categorical features
        """
        with torch.no_grad():
            if not embedding:
                # one-hot branch expects float input
                Z_tr = trained_model.encode(torch.tensor(X_train, dtype=torch.float32)).numpy()
                Z_te = trained_model.encode(torch.tensor(X_test, dtype=torch.float32)).numpy()
            else:
                # embedding branch: X_cat is a dict keyed by column names
                Z_tr_dict = trained_model.encode(X_train)
                Z_te_dict = trained_model.encode(X_test)
                # Concatenate the per-column scalar embeddings along axis=1
                Z_tr = np.concatenate([Z_tr_dict[col].cpu().numpy() for col in sorted(Z_tr_dict.keys())], axis=1)
                Z_te = np.concatenate([Z_te_dict[col].cpu().numpy() for col in sorted(Z_te_dict.keys())], axis=1)
        return Z_tr, Z_te

    def run(self, X_train, X_test, embedding=False):
        """Main pipeline to train autoencoder and extract embeddings."""
        # Set input dimension
        self.input_dim = X_train.shape[1]
        
        # Build and train model
        self.build_model()
        
        # Convert DataFrames to numpy arrays before creating tensors
        X_train_np = X_train.to_numpy()
        X_test_np = X_test.to_numpy()
        
        self.train_model(X_train_np, X_test_np)
        
        # Extract embeddings
        with torch.no_grad():
            # Convert numpy arrays to tensors before encoding
            X_train_tensor = torch.tensor(X_train_np, dtype=torch.float32)
            X_test_tensor = torch.tensor(X_test_np, dtype=torch.float32)
            Z_tr = self.encode(X_train_tensor).cpu().numpy()
            Z_te = self.encode(X_test_tensor).cpu().numpy()
        
        # Create DataFrames with named columns
        cols = [f"_{i}" for i in range(self.encoding_dim)]
        return pd.DataFrame(Z_tr, columns=cols), pd.DataFrame(Z_te, columns=cols)



class BaseNumericalAutoencoder(BaseAutoencoder):
    def __init__(self,
                 encoding_dim: int = 2,
                 hidden_dims: list[int] | None = None,
                 lr: float = 1e-3,
                 epochs: int = 100,
                 batch_size: int = 64,
                 scale: str | None = "minmax"):
        super().__init__(
            encoding_dim=encoding_dim,
            hidden_dims=hidden_dims,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size
        )
        # choose a scaler or None
        if scale == "minmax":
            self.scaler = MinMaxScaleTransform()
        elif scale == "standard":
            self.scaler = StandardScaleTransform()
        elif scale is None:
            self.scaler = None
        else:
            raise ValueError(f"Unknown scale mode: {scale!r}")

    def run(self,
            X_train_num: pd.DataFrame,
            X_test_num: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        # if scaler is set, apply it; otherwise assume data already scaled
        if self.scaler is not None:
            X_tr_scaled, X_te_scaled = self.scaler.transform(
                X_train_num, X_test_num,
                numerical_cols=X_train_num.columns,
                categorical_cols=[]
            )
        else:
            X_tr_scaled, X_te_scaled = X_train_num.copy(), X_test_num.copy()

        # now hand off to BaseAutoencoder.run (which
        # will do its own build/train/encode steps)
        return super().run(X_tr_scaled, X_te_scaled)