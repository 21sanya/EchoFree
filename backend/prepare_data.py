import librosa
import numpy as np

# Load clean and noisy audio
clean_audio, sr = librosa.load("audio/sample.wav", sr=None)
noisy_audio, _ = librosa.load("audio/noisy.wav", sr=sr)

# Convert to spectrograms
clean_spec = np.abs(librosa.stft(clean_audio))
noisy_spec = np.abs(librosa.stft(noisy_audio))

# Normalize (0–1 range)
clean_spec = clean_spec / np.max(clean_spec)
noisy_spec = noisy_spec / np.max(noisy_spec)

# Save as numpy files
np.save("audio/clean_spec.npy", clean_spec)
np.save("audio/noisy_spec.npy", noisy_spec)

print("Spectrogram data prepared and saved.")
