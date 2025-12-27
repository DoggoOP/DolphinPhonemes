import os
import numpy as np
import pandas as pd
from scipy.io import wavfile
from tqdm import tqdm

def calculate_snr(signal, noise):
    """
    Calcola il rapporto segnale/rumore (SNR) in dB.
    """
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        return float('inf')  # Evita divisione per zero
    return 10 * np.log10(signal_power / noise_power)

def process_wav_files(root_dir, noise_path, output_csv):
    """
    Scansiona ricorsivamente le cartelle e calcola l'SNR di ciascun file WAV.
    """
    # Carica il file di rumore
    noise_rate, noise_data = wavfile.read(noise_path)
    if len(noise_data.shape) > 1:
        noise_data = np.mean(noise_data, axis=1)  # Converti a mono se necessario
    
    results = []
    
    for dirpath, _, filenames in os.walk(root_dir):
        for file in tqdm(filenames):
            if file.endswith(".wav") and file != "noise.wav":
                file_path = os.path.join(dirpath, file)
                try:
                    rate, data = wavfile.read(file_path)
                    if rate != 192000:
                        print(f"Warning: {file} ha un sample rate di {rate}, non 192000 Hz")
                    
                    if len(data.shape) > 1:
                        data = np.mean(data, axis=1)  # Converti a mono se necessario
                    
                    duration = len(data) / rate
                    snr_value = calculate_snr(data, noise_data[:len(data)])
                    
                    results.append([os.path.basename(dirpath), file, duration, snr_value])
                except Exception as e:
                    print(f"Errore con il file {file_path}: {e}")
    
    df = pd.DataFrame(results, columns=["Directory", "File", "Durata (s)", "SNR (dB)"])
    df.to_csv(output_csv, index=False)
    print(f"CSV salvato in {output_csv}")

if __name__ == "__main__":
    root_directory = os.getcwd()
    noise_wav_path = os.path.join(root_directory, "noise.wav")
    output_csv_path = os.path.join(root_directory, "snr_results.csv")
    
    process_wav_files(root_directory, noise_wav_path, output_csv_path)
