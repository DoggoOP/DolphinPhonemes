import os
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, filtfilt
from tqdm import tqdm

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

def calculate_snr_mean(signal, noise):
    """
    Calcola il rapporto segnale/rumore (SNR) medio in dB.
    """
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        return float('inf')  # Evita divisione per zero
    return 10 * np.log10(np.sqrt(signal_power) / np.sqrt(noise_power))

def find_peak_frequency(signal, fs):
    freqs = np.fft.rfftfreq(len(signal), 1/fs)
    spectrum = np.abs(np.fft.rfft(signal))
    peak_freq = freqs[np.argmax(spectrum)]
    return peak_freq / 1000  # Converti in kHz

def calculate_snr_peak(signal, noise):
    def find_peak_frequency(signal, fs):
        freqs = np.fft.rfftfreq(len(signal), 1/fs)
        spectrum = np.abs(np.fft.rfft(signal))
        peak_freq = freqs[np.argmax(spectrum)]
        return peak_freq / 1000  # Converti in kHz
    """
    Calcola il rapporto segnale/rumore (SNR) picco in dB.
    """
    peak_signal = np.max(np.abs(signal))
    mean_noise = np.mean(np.abs(noise))
    if mean_noise == 0:
        return float('inf')  # Evita divisione per zero
    return 10 * np.log10(peak_signal / mean_noise)

def process_wav_files(root_dir, noise_path, output_csv):
    """
    Scansiona ricorsivamente le cartelle e calcola l'SNR di ciascun file WAV.
    """
    # Carica il file di rumore
    noise_rate, noise_data = wavfile.read(noise_path)
    if len(noise_data.shape) > 1:
        noise_data = np.mean(noise_data, axis=1)  # Converti a mono se necessario
    noise_data = butter_bandpass_filter(noise_data, 5000, noise_rate / 2 * 0.99, noise_rate)
    
    results = []
    
    for dirpath, _, filenames in os.walk(root_dir):
        print (dirpath)
        for file in tqdm(filenames):
            if file.endswith(".wav") and file != "noise.wav":
                file_path = os.path.join(dirpath, file)
                try:
                    rate, data = wavfile.read(file_path)
                    if rate != 192000:
                        print(f"Warning: {file} ha un sample rate di {rate}, non 192000 Hz")
                    
                    if len(data.shape) > 1:
                        data = np.mean(data, axis=1)  # Converti a mono se necessario
                    
                    data = butter_bandpass_filter(data, 5000, rate / 2 * 0.99, rate)
                    duration = len(data) / rate
                    
                    start_idx = np.random.randint(0, len(noise_data) - len(data))
                    noise_segment = noise_data[start_idx:start_idx + len(data)]
                    
                    snr_mean = calculate_snr_mean(data, noise_segment)
                    snr_peak = calculate_snr_peak(data, noise_segment)
                    peak_frequency = find_peak_frequency(data, rate)
                    
                    results.append([os.path.basename(dirpath), file, duration, snr_mean, snr_peak, peak_frequency])
                except Exception as e:
                    print(f"Errore con il file {file_path}: {e}")
    
    df = pd.DataFrame(results, columns=["Directory", "File", "Durata (s)", "SNR Medio (dB)", "SNR Picco (dB)", "Frequenza Picco (kHz)"])
    df.to_csv(output_csv, index=False)
    print(f"CSV salvato in {output_csv}")

if __name__ == "__main__":
    root_directory = os.getcwd()
    noise_wav_path = os.path.join(root_directory, "noise.wav")
    output_csv_path = os.path.join(root_directory, "snr_results.csv")
    
    process_wav_files(root_directory, noise_wav_path, output_csv_path)
