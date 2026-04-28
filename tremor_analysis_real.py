import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("a10.csv")

signal = data['value'].values
t = np.arange(len(signal))

# -------- TIME DOMAIN --------
plt.figure()
plt.plot(t, signal)
plt.title("Time Domain Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.show()

#Correction 1

signal = signal - np.mean(signal)

# -------- FREQUENCY DOMAIN --------
fft_values = np.fft.fft(signal)
frequencies = np.fft.fftfreq(len(t), t[1] - t[0])

positive_freqs = frequencies[:len(frequencies)//2]
positive_fft = np.abs(fft_values[:len(fft_values)//2])

# 🔥 Find peak FIRST
peak_index = np.argmax(positive_fft)
peak_frequency = positive_freqs[peak_index]


# Plot frequency spectrum
plt.figure()
plt.plot(positive_freqs, positive_fft)

# Highlight peak
plt.scatter(peak_frequency, positive_fft[peak_index], color='red', label='Peak')
plt.axvline(x=peak_frequency, color='red', linestyle='--')

plt.title("Frequency Domain (FFT)")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.legend()
plt.show()

# Find peak frequency
peak_index = np.argmax(positive_fft)
peak_frequency = positive_freqs[peak_index]

print("Detected Tremor Frequency:", peak_frequency, "Hz")

if 4 <= peak_frequency <= 6:
    print("Possible Tremor Detected (Parkinson's range)")
else:
    print("No significant tremor detected")