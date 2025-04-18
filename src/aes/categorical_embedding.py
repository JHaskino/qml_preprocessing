import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np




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
        super().__init__()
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
    
    def encode_categorical_features(self, X_train_cat, X_test_cat, trained_model):
        with torch.no_grad():
            # Encode train set
            X_train_encoded_dict = trained_model.encode(X_train_cat)
            X_train_encoded = np.concatenate([X_train_encoded_dict[col].cpu()
                                            for col in sorted(X_train_encoded_dict.keys())], axis=1)
            
            # Encode test set
            X_test_encoded_dict = trained_model.encode(X_test_cat)
            X_test_encoded = np.concatenate([X_test_encoded_dict[col].cpu() 
                                            for col in sorted(X_test_encoded_dict.keys())], axis=1)
            
        return X_train_encoded, X_test_encoded

    def run_embedder(self, X_train_cat, X_test_cat, epochs=100, batch_size=64, learning_rate=0.001):
        # Convert each categorical column to tensor of shape [num_samples, 1]
        X_train_tensors = {}
        X_test_tensors = {}
        for col in X_train_cat.columns:
            X_train_tensors[col] = torch.tensor(X_train_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
            X_test_tensors[col] = torch.tensor(X_test_cat[col].cat.codes.values, dtype=torch.long).unsqueeze(1)
        
        # Train the embedder
        self.train_embedder(X_train_tensors, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
        
        # Encode both train and test sets
        X_train_encoded, X_test_encoded = self.encode_categorical_features(X_train_tensors, X_test_tensors, self)
        
        return X_train_encoded, X_test_encoded
    


