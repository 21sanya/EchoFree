#import librosa

#audio, sr = librosa.load("audio/sample.wav", sr=None)

#print("Sample Rate:", sr)
#print("Total Samples:", len(audio))
#print("Duration (seconds):", len(audio) / sr) 

import librosa
import librosa.display
import matplotlib.pyplot as plt

# Load audio
audio, sr = librosa.load("audio/sample.wav", sr=None)

# Plot waveform
plt.figure(figsize=(10, 3))
librosa.display.waveshow(audio, sr=sr)
plt.title("Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.show()

# Create spectrogram
spec = librosa.stft(audio)
spec_db = librosa.amplitude_to_db(abs(spec))

plt.figure(figsize=(10, 4))
librosa.display.specshow(spec_db, sr=sr, x_axis="time", y_axis="hz")
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram")
plt.show()
