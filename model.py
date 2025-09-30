import torch
import torch.nn as nn
class Autoencoder(nn.Module):
    def __init__(self, n_feature : int):
        super(Autoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),  # Input layer (784 features) to hidden layer 1 (128 features)
            nn.ReLU(),
            nn.Linear(128, 64),       # Hidden layer 1 to hidden layer 2
            nn.ReLU(),
            nn.Linear(64, 12),        # Hidden layer 2 to hidden layer 3
            nn.ReLU(),
            nn.Linear(12, n_feature)          # Hidden layer 3 to latent space (3 features)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(n_feature, 12),         # Latent space to hidden layer 3
            nn.ReLU(),
            nn.Linear(12, 64),        # Hidden layer 3 to hidden layer 2
            nn.ReLU(),
            nn.Linear(64, 128),       # Hidden layer 2 to hidden layer 1
            nn.ReLU(),
            nn.Linear(128, 28 * 28),  # Hidden layer 1 to output layer (784 features)
            nn.Sigmoid()              # Sigmoid activation to scale output to [0, 1]
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded