import os
import numpy as np
import pandas as pd
import scipy.io.wavfile as wav
from scipy.signal import butter, filtfilt
from glob import glob
from tqdm import tqdm

def highpass_filter(data, rate, cutoff=5000, order=5):
    """
    Applica un filtro passa-alto Butterworth di ordine 'order' con frequenza di taglio 'cutoff'.
    """
    nyq = 0.5 * rate
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    filtered_data = filtfilt(b, a, data)
    return filtered_data

# Carica il file noise.wav e filtra il rumore
noise_rate, noise = wav.read("noise.wav")
noise = noise.astype(np.float32)
if noise.ndim > 1:
    # Se il file ha più canali, prendi la media
    noise = noise.mean(axis=1)

# Rimuove il DC offset e applica il filtro passa-alto per isolare la banda utile
noise = noise - np.mean(noise)
noise_filtered = highpass_filter(noise, noise_rate, cutoff=5000, order=5)
noise_power = np.var(noise_filtered)

# Trova tutti i file .wav nelle sottocartelle che contengono 'whistle' nel nome
wav_files = glob("**/*.wav", recursive=True)

# Lista per salvare i risultati
results = []

for file in tqdm(wav_files, desc="Processing files"):
    rate, wave_data = wav.read(file)
    wave_data = wave_data.astype(np.float32)
    if wave_data.ndim > 1:
        # Se il file ha più canali, prendi la media
        wave_data = wave_data.mean(axis=1)
        
    # Rimuovi il DC offset e applica il filtro passa-alto
    wave_data = wave_data - np.mean(wave_data)
    wave_filtered = highpass_filter(wave_data, rate, cutoff=5000, order=5)
    
    # Calcola la potenza del segnale nella banda d'interesse
    signal_power = np.var(wave_filtered)
    
    # Calcola l'SNR in dB
    snr_db = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else np.nan
    
    # Calcola la durata del segnale
    duration = len(wave_data) / rate
    
    # Aggiunge i risultati: nome file, durata, potenza del segnale, potenza del rumore, SNR
    results.append([file, duration, signal_power, noise_power, snr_db])

# Crea un DataFrame e salva i risultati in un file CSV
df = pd.DataFrame(results, columns=["filename", "duration", "signal_power", "noise_power", "SNR_dB"])
df.to_csv("whistles_snr_stats.csv", index=False)
