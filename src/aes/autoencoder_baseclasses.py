import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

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
        self.train_model(X_train, X_test)
        
        # Extract embeddings
        with torch.no_grad():
            # Convert numpy arrays to tensors before encoding
            X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
            Z_tr = self.encode(X_train_tensor).cpu().numpy()
            Z_te = self.encode(X_test_tensor).cpu().numpy()
        
        # Create DataFrames with named columns
        cols = [f"_{i}" for i in range(self.encoding_dim)]
        return pd.DataFrame(Z_tr, columns=cols), pd.DataFrame(Z_te, columns=cols)
