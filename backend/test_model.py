import torch
from autoencoder import DenoisingAutoencoder

# Create dummy input (fake spectrogram frame)
x = torch.randn(1, 1025)

model = DenoisingAutoencoder()
y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
