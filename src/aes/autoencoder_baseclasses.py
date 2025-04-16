import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

class BaseAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = None
        self.encoding_dim = None
        self.hidden_dims = None
        self.learning_rate = None 
        self.epochs = None
        self.batch_size = None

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
        return pd.DataFrame(np.concatenate([X_encoded_cat, X_num], axis=1))
    
    def run_encoder(self, X_train_cat_oh, X_test_cat_oh):
        self.build_model()
        self.train_model(X_train_cat_oh, X_test_cat_oh)

        return self
