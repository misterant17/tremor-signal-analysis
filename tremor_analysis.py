import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Create time
t = np.linspace(0, 10, 500)

# Step 2: Create signal (5 Hz tremor)
signal = np.sin(2 * np.pi * 5 * t)

# Step 3: Add noise
noise = 0.5 * np.random.randn(len(t))
noisy_signal = signal + noise

# -------- TIME DOMAIN --------
plt.figure()
plt.plot(t, noisy_signal)
plt.title("Time Domain Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.show()

# -------- FREQUENCY DOMAIN --------
fft_values = np.fft.fft(noisy_signal)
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