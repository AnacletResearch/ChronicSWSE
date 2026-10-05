import numpy as np
from scipy.signal import iirdesign, filtfilt

def filter_EEG(raw_EEG, fs, first_stopband, first_passband, second_passband, second_stopband, stopband_attenuation, window_ms):
    # Normalize frequencies by Nyquist
    nyquist_hz = 0.5 * fs
    passband_norm = [first_passband / nyquist_hz, second_passband / nyquist_hz]
    stopband_norm = [first_stopband / nyquist_hz, second_stopband / nyquist_hz]
    passband_ripple_db = 1
    
    filter_b, filter_a = iirdesign(
        wp=passband_norm,
        ws=stopband_norm,
        gpass=passband_ripple_db,
        gstop=stopband_attenuation,
        ftype='butter')
    bandpass_EEG = filtfilt(filter_b, filter_a, raw_EEG)

    print(f"Filter order: {len(filter_a) - 1}")

    # Moving window RMS
    window_samples = int((window_ms / 1000) * fs)
    bandpass_EEG_squared = bandpass_EEG**2
    
    # Moving average of squared signal
    kernel = np.ones(window_samples) / window_samples
    smooth_sq = np.convolve(bandpass_EEG_squared, kernel, mode='same')
    RMS = np.sqrt(smooth_sq)
    cubed_RMS = RMS ** 3
    
    return bandpass_EEG, cubed_RMS