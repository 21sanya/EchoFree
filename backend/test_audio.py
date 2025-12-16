import librosa

audio, sr = librosa.load("audio/sample.wav", sr=None)

print("Sample Rate:", sr)
print("Total Samples:", len(audio))
print("Duration (seconds):", len(audio) / sr)
