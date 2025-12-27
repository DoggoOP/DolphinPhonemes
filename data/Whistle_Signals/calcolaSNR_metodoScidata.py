import os
import numpy as np
import pandas as pd
import scipy.io.wavfile as wav
from scipy.stats import skew, kurtosis
from glob import glob
from tqdm import tqdm

# Carica il file di rumore
noise_rate, noise = wav.read("noise.wav")
noise = noise - np.mean(noise)
noise_estimation = np.sqrt(np.mean(noise ** 2))

# Trova tutti i file .wav nelle sottocartelle
wav_files = glob("**/*.wav", recursive=True)

# Lista per salvare i risultati
results = []

# Analizza ogni file
for file in tqdm(wav_files, desc="Processing files"):
    rate, wave_data = wav.read(file)
    wave_data = wave_data.astype(np.float32)  # Assicura che sia in formato float
    time_duration = len(wave_data) / rate
    
    # Calcola SNR
    snr = 10 * np.log10(abs(wave_data - np.mean(wave_data)) / noise_estimation)
    
    # Calcola statistiche
    stats = [
        np.min(snr),
        np.percentile(snr, 25),
        np.median(snr),
        np.percentile(snr, 75),
        np.max(snr),
        np.mean(snr),
        np.std(snr),
        skew(snr),
        kurtosis(snr)
    ]
    
    # Salva i risultati
    results.append([file, time_duration] + stats)

# Crea un DataFrame e salva in CSV
df = pd.DataFrame(results, columns=[
    "filename", "duration", "minimum", "first_quartile", "median", "third_quartile", 
    "maximum", "mean", "standard_deviation", "skewness", "kurtosis"
])
df.to_csv("whistles_snr_stats.csv", index=False)
