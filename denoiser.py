from __future__ import annotations
import numpy as np

SNR_SKIP_DB = 30.0  # skip denoising if SNR is already clean


def estimate_snr(waveform: np.ndarray, sr: int, noise_floor_seconds: float = 0.1) -> float:
    """Estimate SNR using the quietest frames as noise reference."""
    frame_len = int(sr * 0.02)  # 20 ms frames
    if len(waveform) < frame_len * 2:
        return 0.0
    frames = [
        waveform[i : i + frame_len]
        for i in range(0, len(waveform) - frame_len, frame_len)
    ]
    energies = np.array([np.mean(f ** 2) for f in frames])
    energies = energies[energies > 0]
    if len(energies) == 0:
        return 0.0
    noise_frames = max(1, int(noise_floor_seconds / 0.02))
    noise_energy = np.mean(np.sort(energies)[:noise_frames])
    signal_energy = np.mean(energies)
    if noise_energy <= 0:
        return 60.0
    snr = 10 * np.log10(signal_energy / noise_energy)
    return float(snr)


def denoise(waveform: np.ndarray, sr: int) -> tuple[np.ndarray, bool, float]:
    """
    Returns (denoised_waveform, was_denoised, snr_db).
    Skips denoising when SNR is already above threshold.
    """
    snr = estimate_snr(waveform, sr)
    if snr >= SNR_SKIP_DB:
        return waveform, False, snr
    try:
        import noisereduce as nr
        denoised = nr.reduce_noise(y=waveform, sr=sr, prop_decrease=0.8)
        return denoised.astype(np.float32), True, snr
    except Exception:
        # noisereduce not installed or failed — return original
        return waveform, False, snr
