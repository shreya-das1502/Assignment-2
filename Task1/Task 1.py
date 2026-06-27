import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, find_peaks
from scipy.stats import zscore

try:
    import neurokit2 as nk
    neurokit_available = True
except:
    neurokit_available = False


# Sampling 
fs = 500
duration = 10
t = np.arange(0,duration,1/fs)   # time vector

# Generating ECG Signal
if neurokit_available:
    ecg = nk.ecg_simulate(
        duration=duration,
        sampling_rate=fs,
        heart_rate=72
    )
else:
    ecg = (
        np.sin(2*np.pi*1.2*t)
        + 0.25*np.sin(2*np.pi*2.4*t)
        + 0.1*np.sin(2*np.pi*3.6*t)
    )

# Adding Gaussian Noise
signal_power = np.mean(ecg**2)
snr_db = 20
noise_power = signal_power/(10**(snr_db/10))
gaussian_noise = np.random.normal(
    0,
    np.sqrt(noise_power),
    len(ecg)
)

# Adding Powerline Interference
powerline_interference = 0.1*np.sin(2*np.pi*50*t)

# Adding Baseline Wander
baseline_wander = 0.3*np.sin(2*np.pi*0.3*t)

# Final ECG with Noise
ecg_noise = (ecg + gaussian_noise + powerline_interference + baseline_wander)

# Plot Clean vs Noisy ECG
plt.figure(figsize=(14,4))
plt.plot(t, ecg)
plt.title("Clean Synthetic ECG")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid()
plt.savefig("Clean_ECG_Wave")

plt.figure(figsize=(14,4))
plt.plot(t, ecg_noise)
plt.title("Noisy ECG Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.grid()
plt.savefig("Noisy_ECG_Wave")

# Notch Filter to Remove Powerline Interference
f0 = 50
Q = 30
b_notch, a_notch = iirnotch(f0, Q, fs)
ecg_notch = filtfilt(b_notch,a_notch,ecg_noise)

# Bandpass Filter to Remove Baseline Wander & High Frequency Noise
lowercut = 0.5
uppercut = 40
b_band, a_band = butter(
    N=4,
    Wn = [lowercut/(fs/2),uppercut/(fs/2)],
    btype = 'band'
)
ecg_filtered = filtfilt(b_band,a_band,ecg_notch)

# Z-Score Normalization
ecg_normalized = zscore(ecg_filtered)

# Plot Each Filter Stage
fig, ax = plt.subplots(
    4,
    1,
    figsize=(15,10),
    sharex=True
)

ax[0].plot(t, ecg_noise)
ax[0].set_title("Noisy ECG")

ax[1].plot(t, ecg_notch)
ax[1].set_title("After Notch Filter")

ax[2].plot(t, ecg_filtered)
ax[2].set_title("After Bandpass Filter")

ax[3].plot(t, ecg_normalized)
ax[3].set_title("After Z-score Normalization")

plt.xlabel("Time (s)")
plt.tight_layout()
plt.savefig("Filtered_ECG")

# Detection of R-Peaks
if neurokit_available:
    signals, info = nk.ecg_peaks(
        ecg_filtered,
        sampling_rate=fs
    )
    rpeaks = info["ECG_R_Peaks"]
else:
    rpeaks, _ = find_peaks(
        ecg_filtered,
        distance=0.5*fs,
        prominence=np.std(ecg_filtered)
    )

# Plot ECG with R-Peaks
plt.figure(figsize=(15,4))
plt.plot(
    t,
    ecg_filtered,
    label="Filtered ECG"
)
plt.scatter(
    t[rpeaks],
    ecg_filtered[rpeaks],
    color='red',
    label='R Peaks'
)
plt.title("Detected R Peaks")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid()
plt.savefig("RPeaks_ECG")\

rr_intervals_sec = np.diff(       #R to R Interval Calculation
    rpeaks
)/fs
rr_intervals_ms = (
    rr_intervals_sec * 1000
)
print("\nRR Intervals (ms)\n")
print(rr_intervals_ms)

# HRV Feature Extraction
mean_rr = np.mean(rr_intervals_ms)        # mean RR
sdnn = np.std(rr_intervals_ms, ddof=1)    # standard dev of RR intervals
rr_diff = np.diff(rr_intervals_ms)        
rmssd = np.sqrt(np.mean(rr_diff**2))      # RMSSD
nn50 = np.sum(np.abs(rr_diff) > 50)
pnn50 = (nn50 / len(rr_diff))*100         # % of RR differences > 50ms
lf_hf_ratio = np.nan
if neurokit_available:
    try:
        peak_dict = {
            "ECG_R_Peaks": rpeaks
        }
        hrv_freq = nk.hrv_frequency(
            peak_dict,
            sampling_rate=fs,
            show=False
        )
        lf_hf_ratio = hrv_freq[
            "HRV_LFHF"
        ].values[0]
    except:
        pass

# Display Results
print("\nHRV FEATURES\n")
print(f"Mean RR : {mean_rr:.2f} ms")
print(f"SDNN    : {sdnn:.2f} ms")
print(f"RMSSD   : {rmssd:.2f} ms")
print(f"pNN50   : {pnn50:.2f} %")
print(f"LF/HF   : {lf_hf_ratio:.2f}")