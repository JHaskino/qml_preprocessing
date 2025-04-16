# import torch
# import torch.nn as nn
# import torch.optim as optim
# from sklearn.preprocessing import OneHotEncoder, StandardScaler
# import numpy as np
# import pandas as pd

# class Autoencoder(nn.Module):
#     def __init__(self, input_dim, encoding_dim=2, hidden_dims=(64, 32)):
#         super(Autoencoder, self).__init__()
        
#         # Encoder
#         encoder_layers = []
#         prev_dim = input_dim
#         for h in hidden_dims:
#             encoder_layers.append(nn.Linear(prev_dim, h))
#             encoder_layers.append(nn.ReLU())
#             prev_dim = h
#         encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
#         encoder_layers.append(nn.ReLU())
#         self.encoder = nn.Sequential(*encoder_layers)
        
#         # Decoder
#         decoder_layers = []
#         prev_dim = encoding_dim
#         for h in reversed(hidden_dims):
#             decoder_layers.append(nn.Linear(prev_dim, h))
#             decoder_layers.append(nn.ReLU())
#             prev_dim = h
#         decoder_layers.append(nn.Linear(prev_dim, input_dim))
#         decoder_layers.append(nn.Sigmoid())
#         self.decoder = nn.Sequential(*decoder_layers)

#     def forward(self, x):
#         encoded = self.encoder(x)
#         decoded = self.decoder(encoded)
#         return decoded

#     def encode(self, x):
#         return self.encoder(x)

# def train_autoencoder(model, X_train, X_val, epochs=500, batch_size=64, lr=0.001, device='cpu'):
#     model.to(device)
#     criterion = nn.BCELoss()
#     optimizer = optim.Adam(model.parameters(), lr=lr)

#     train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
#     val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

#     for epoch in range(epochs):
#         model.train()
#         idx = np.random.permutation(len(train_tensor))
#         for i in range(0, len(train_tensor), batch_size):
#             batch_idx = idx[i:i+batch_size]
#             batch = train_tensor[batch_idx]

#             optimizer.zero_grad()
#             outputs = model(batch)
#             loss = criterion(outputs, batch)
#             loss.backward()
#             optimizer.step()

#         if (epoch + 1) % 100 == 0 or epoch == 0:
#             model.eval()
#             with torch.no_grad():
#                 val_loss = criterion(model(val_tensor), val_tensor)
#             print(f"Epoch {epoch+1}/{epochs}, Val Loss: {val_loss.item():.4f}")

#     return model

# class SimpleAutoencoder(nn.Module):
#     def __init__(self, input_dim, encoding_dim=2):
#         super(SimpleAutoencoder, self).__init__()
#         self.encoder = nn.Sequential(
#             nn.Linear(input_dim, encoding_dim),
#             nn.ReLU()
#         )
#         self.decoder = nn.Sequential(
#             nn.Linear(encoding_dim, input_dim),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         return self.decoder(self.encoder(x))

#     def encode(self, x):
#         return self.encoder(x)

# def train_simple_autoencoder(model, X_train, X_val, epochs=2000, batch_size=64, lr=0.0008, device='cpu'):
#     model.to(device)
#     optimizer = optim.Adam(model.parameters(), lr=lr)
#     criterion = nn.BCELoss()

#     X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
#     X_val = torch.tensor(X_val, dtype=torch.float32).to(device)

#     for epoch in range(epochs):
#         model.train()
#         perm = torch.randperm(X_train.size(0))
#         for i in range(0, X_train.size(0), batch_size):
#             batch_idx = perm[i:i+batch_size]
#             batch = X_train[batch_idx]
#             optimizer.zero_grad()
#             output = model(batch)
#             loss = criterion(output, batch)
#             loss.backward()
#             optimizer.step()

#         if (epoch + 1) % 500 == 0 or epoch == 0:
#             model.eval()
#             with torch.no_grad():
#                 val_loss = criterion(model(X_val), X_val)
#             print(f"[Epoch {epoch+1}] Val Loss: {val_loss.item():.4f}")
#     return model


# from src import dataset_subclasses as ds

# def main(encoding_dim, epochs):

#     # Run your preprocessor
#     # preprocessor = ds.ObesityScalerPreprocessor()
#     preprocessor = ds.CoverageScalerPreprocessor()
#     # preprocessor = ds.TitanicSurvivalScalerPreprocessor()
#     X_train, X_test, y_train, y_test = preprocessor.process_dataset()

#     # Separate features
#     categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
#     numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

#     # One-hot encode categorical features
#     ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
#     X_train_cat_ohe = ohe.fit_transform(X_train[categorical_cols])
#     X_test_cat_ohe = ohe.transform(X_test[categorical_cols])

#     # Define and train PyTorch autoencoder
#     input_dim = X_train_cat_ohe.shape[1]
#     # autoencoder = Autoencoder(input_dim=input_dim, encoding_dim=encoding_dim, hidden_dims=(64, 32))
#     # trained_model = train_autoencoder(autoencoder, X_train_cat_ohe, X_test_cat_ohe, epochs=epochs, batch_size=64)

#     autoencoder = SimpleAutoencoder(input_dim=input_dim, encoding_dim=encoding_dim)
#     trained_model = train_simple_autoencoder(autoencoder, X_train_cat_ohe, X_test_cat_ohe, epochs=epochs)

#     # Get compressed features
#     with torch.no_grad():
#         X_train_cat_compressed = trained_model.encode(torch.tensor(X_train_cat_ohe, dtype=torch.float32)).numpy()
#         X_test_cat_compressed = trained_model.encode(torch.tensor(X_test_cat_ohe, dtype=torch.float32)).numpy()

#     # Scale numerical features
#     scaler = StandardScaler()
#     X_train_num_scaled = scaler.fit_transform(X_train[numerical_cols])
#     X_test_num_scaled = scaler.transform(X_test[numerical_cols])

#     # Concatenate
#     X_train_combined = np.concatenate([X_train_cat_compressed, X_train_num_scaled], axis=1)
#     X_test_combined = np.concatenate([X_test_cat_compressed, X_test_num_scaled], axis=1)

#     # Output as DataFrames
#     cat_dim = X_train_cat_compressed.shape[1]
#     compressed_cat_cols = [f"cat_embed_{i}" for i in range(cat_dim)]

#     X_train_combined_df = pd.DataFrame(X_train_combined, columns=compressed_cat_cols + numerical_cols)
#     X_test_combined_df = pd.DataFrame(X_test_combined, columns=compressed_cat_cols + numerical_cols)

#     print("🔍 Compressed + numerical columns:", X_train_combined_df.columns.tolist())

#     return X_train_combined_df, X_test_combined_df, y_train, y_test


import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import pandas as pd

# Redesigned Autoencoder Without ReLU at the Bottleneck
class Autoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim=2, hidden_dims=(64, 32)):
        super(Autoencoder, self).__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h))
            encoder_layers.append(nn.ReLU())
            prev_dim = h
        # Remove ReLU from the last layer to avoid killing latent dimensions
        encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = encoding_dim
        for h in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(prev_dim, h))
            decoder_layers.append(nn.ReLU())
            prev_dim = h
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Sigmoid())  # retains output in (0,1)
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        return self.encoder(x)

# Redesigned Simple Autoencoder Without Bottleneck ReLU
class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim, encoding_dim=2):
        super(SimpleAutoencoder, self).__init__()
        # Remove the activation after the bottleneck layer
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoding_dim)
            # No ReLU here to allow latent values to freely take on positive and negative values
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, input_dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)

def train_autoencoder(model, X_train, X_val, epochs=500, batch_size=64, lr=0.001, device='cpu'):
    model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
    val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

    for epoch in range(epochs):
        model.train()
        idx = np.random.permutation(len(train_tensor))
        for i in range(0, len(train_tensor), batch_size):
            batch_idx = idx[i:i+batch_size]
            batch = train_tensor[batch_idx]
            optimizer.zero_grad()
            outputs = model(batch)
            loss = criterion(outputs, batch)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 100 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(val_tensor), val_tensor)
            print(f"Epoch {epoch+1}/{epochs}, Val Loss: {val_loss.item():.4f}")
    return model

def train_simple_autoencoder(model, X_train, X_val, epochs=2000, batch_size=64, lr=0.0008, device='cpu'):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(X_train.size(0))
        for i in range(0, X_train.size(0), batch_size):
            batch_idx = perm[i:i+batch_size]
            batch = X_train[batch_idx]
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 500 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(X_val), X_val)
            print(f"[Epoch {epoch+1}] Val Loss: {val_loss.item():.4f}")
    return model

# Main processing workflow
def main(encoding_dim, epochs):
    # Run your preprocessor from ds (assumed to be in your src module)
    from src import dataset_subclasses as ds
    # Select the appropriate preprocessor
    # preprocessor = ds.CoverageScalerPreprocessor()
    preprocessor = ds.TitanicSurvivalScalerPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.process_dataset()

    # Separate features into categorical and numerical
    categorical_cols = [col for col in X_train.columns if str(X_train[col].dtype) == "category"]
    numerical_cols = [col for col in X_train.columns if col not in categorical_cols]

    # One-hot encode the categorical features
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_train_cat_ohe = ohe.fit_transform(X_train[categorical_cols])
    X_test_cat_ohe = ohe.transform(X_test[categorical_cols])

    # Define and train the autoencoder for categorical data
    input_dim = X_train_cat_ohe.shape[1]
    # For example, using the simple autoencoder:
    autoencoder = SimpleAutoencoder(input_dim=input_dim, encoding_dim=encoding_dim)
    trained_model = train_simple_autoencoder(autoencoder, X_train_cat_ohe, X_test_cat_ohe, epochs=epochs)

    # autoencoder = Autoencoder(input_dim=input_dim, encoding_dim=encoding_dim, hidden_dims=(64, 32))
    # trained_model = train_autoencoder(autoencoder, X_train_cat_ohe, X_test_cat_ohe, epochs=epochs, batch_size=64)


    # Extract the compressed representations
    with torch.no_grad():
        X_train_cat_compressed = trained_model.encode(torch.tensor(X_train_cat_ohe, dtype=torch.float32)).numpy()
        X_test_cat_compressed = trained_model.encode(torch.tensor(X_test_cat_ohe, dtype=torch.float32)).numpy()

    # Scale numerical features
    scaler = StandardScaler()
    X_train_num_scaled = scaler.fit_transform(X_train[numerical_cols])
    X_test_num_scaled = scaler.transform(X_test[numerical_cols])

    # Concatenate the compressed categorical features with the scaled numerical features
    X_train_combined = np.concatenate([X_train_cat_compressed, X_train_num_scaled], axis=1)
    X_test_combined = np.concatenate([X_test_cat_compressed, X_test_num_scaled], axis=1)

    # Create DataFrames for output
    cat_dim = X_train_cat_compressed.shape[1]
    compressed_cat_cols = [f"cat_embed_{i}" for i in range(cat_dim)]
    combined_cols = compressed_cat_cols + numerical_cols

    X_train_combined_df = pd.DataFrame(X_train_combined, columns=combined_cols)
    X_test_combined_df = pd.DataFrame(X_test_combined, columns=combined_cols)

    print("🔍 Compressed + numerical columns:", X_train_combined_df.columns.tolist())
    return X_train_combined_df, X_test_combined_df, y_train, y_test

# Example usage:
if __name__ == '__main__':
    train_df, test_df, y_train, y_test = main(encoding_dim=2, epochs=2000)
