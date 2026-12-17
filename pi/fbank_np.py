"""NumPy re-implementation of the EAT/AST front end (torchaudio.compliance.kaldi.fbank with the training
settings: 16 kHz, 25 ms Hanning window, 10 ms shift, 128 mel bins, htk_compat, no dither, no energy),
plus padding to 1024 frames and EAT normalisation. Runs on the Pi without torch (numpy >= 1.19).
Checked against torchaudio by check_fbank.py.
"""
import numpy as np

SR, WIN, HOP, NFFT, NMEL, FRAMES = 16000, 400, 160, 512, 128, 1024
MEAN, STD = -4.268, 4.569  # EAT normalisation (train_v3.EATModel)


def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def _mel_banks():
    nb = NFFT // 2
    fft_mel = _mel(np.arange(nb) * (SR / NFFT))
    lo, hi = _mel(20.0), _mel(SR / 2.0)
    d = (hi - lo) / (NMEL + 1)
    left = lo + np.arange(NMEL)[:, None] * d
    center, right = left + d, left + 2 * d
    up = (fft_mel[None] - left) / (center - left)
    down = (right - fft_mel[None]) / (right - center)
    w = np.maximum(0.0, np.minimum(up, down))
    return np.pad(w, ((0, 0), (0, 1))).astype(np.float32)  # (128, 257); Nyquist bin weight 0, as in Kaldi


MEL = _mel_banks()
HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / (WIN - 1))).astype(np.float32)


def fbank(wav):
    """wav: float32 mono 16 kHz in [-1, 1] -> (frames, 128) log-mel, as torchaudio kaldi.fbank."""
    w = wav.astype(np.float32)
    w = w - w.mean()  # train_v3: w - w.mean() before fbank (int scaling cancels: *32768/32768)
    n = 1 + (len(w) - WIN) // HOP
    if n < 1:
        return np.zeros((0, NMEL), np.float32)
    idx = np.arange(WIN)[None] + HOP * np.arange(n)[:, None]
    fr = w[idx]
    fr = fr - fr.mean(1, keepdims=True)  # remove_dc_offset
    fr = np.concatenate([fr[:, :1] - 0.97 * fr[:, :1], fr[:, 1:] - 0.97 * fr[:, :-1]], 1)  # preemphasis
    fr = fr * HANN
    spec = np.abs(np.fft.rfft(fr, NFFT)) ** 2
    with np.errstate(all="ignore"):  # spurious matmul FP warnings with Apple Accelerate
        mel = spec.astype(np.float32) @ MEL.T
    return np.log(np.maximum(mel, np.finfo(np.float32).eps)).astype(np.float32)


def model_input(wav):
    """Clip -> (1, 1024, 128) normalised fbank (zero-padded / truncated like train_v3)."""
    fb = fbank(wav)[:FRAMES]
    fb = np.pad(fb, ((0, FRAMES - len(fb)), (0, 0)))
    return ((fb - MEAN) / (2 * STD))[None].astype(np.float32)


def windows(wav):
    """train_v3 evaluation: start- and end-aligned 10.24 s windows (identical if the clip is short)."""
    n = FRAMES * HOP + (WIN - HOP)
    return [wav[:n], wav[-n:]]


# ---------------------------------------------------------------- CED students (torchaudio MelSpectrogram + AmplitudeToDB)
CED_NFFT, CED_HOP, CED_NMEL, CED_FRAMES = 512, 160, 64, 1012
CED_HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(CED_NFFT) / CED_NFFT)).astype(np.float32)  # periodic Hann


def _htk_mel_banks(n_freqs, f_min, f_max, n_mels, sr):
    """torchaudio.functional.melscale_fbanks(mel_scale='htk', norm=None) -> (n_freqs, n_mels)."""
    all_freqs = np.linspace(0, sr // 2, n_freqs)
    m_min, m_max = 2595.0 * np.log10(1.0 + f_min / 700.0), 2595.0 * np.log10(1.0 + f_max / 700.0)
    f_pts = 700.0 * (10 ** (np.linspace(m_min, m_max, n_mels + 2) / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return np.maximum(0.0, np.minimum(down, up)).astype(np.float32)


CED_MEL = _htk_mel_banks(CED_NFFT // 2 + 1, 0.0, 8000.0, CED_NMEL, SR)


def ced_mel_db(wav):
    """wav float32 16 kHz -> (frames, 64) dB mel, as CEDModel.features (center=True, reflect pad, top_db 120)."""
    w = np.pad(wav.astype(np.float32), (CED_NFFT // 2, CED_NFFT // 2), mode="reflect")
    n = 1 + (len(w) - CED_NFFT) // CED_HOP
    idx = np.arange(CED_NFFT)[None] + CED_HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(w[idx] * CED_HANN, CED_NFFT)) ** 2
    with np.errstate(all="ignore"):
        mel = spec.astype(np.float32) @ CED_MEL
    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    return np.maximum(db, db.max() - 120.0).astype(np.float32)


def ced_input(wav):
    """Window -> (1, 1012, 64) model input (zero-padded / truncated in the waveform domain like train_v3)."""
    n = 1010 * CED_HOP + 240
    w = np.zeros(n, np.float32); w[:min(n, len(wav))] = wav[:n]
    return ced_mel_db(w)[:CED_FRAMES][None]


def ced_windows(wav):
    n = 1010 * CED_HOP + 240
    return [wav[:n], wav[-n:]]
