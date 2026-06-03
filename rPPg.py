import cv2
import numpy as np
from glob import glob
from scipy.signal import butter, filtfilt


def bandpass(signal, fs=30, low=0.7, high=4.0):
    nyq = 0.5 * fs
    b, a = butter(3, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, signal)


frames = sorted(glob("frames/*.png"))

green_signal = []

for f in frames:
    img = cv2.imread(f)
    if img is None:
        continue

# ROI: Face Center (Simplification!)
# Average pixel color in the ROI
# rPPG is based on the fact that blood flow influences the green channel the most
    h, w = img.shape[:2]
    roi = img[h//3:2*h//3, w//3:2*w//3]

    mean_color = np.mean(roi, axis=(0,1))
    green_signal.append(mean_color[1])  # G channel

# Convert to a numpy array for signal processing           
green_signal = np.array(green_signal)


# We remove noise: movement, lighting, compression artifacts
# We leave only the frequency range corresponding to the human pulse
filtered = bandpass(green_signal, fs=30)


# Converting a signal from the time domain to the frequency domain
fft = np.fft.rfft(filtered)

# Frequency axis for spectrum interpretation
freqs = np.fft.rfftfreq(len(filtered), d=1/30)

# Find the dominant frequency (presumably the heart rhythm)
peak_freq = freqs[np.argmax(np.abs(fft))]

# Translated Hz -> BPM (beats per minute)
bpm = peak_freq * 60

print("Estimated BPM:", bpm)

