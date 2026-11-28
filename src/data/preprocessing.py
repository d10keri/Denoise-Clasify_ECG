"""
preprocessing.py
Preprocessing Phase 1: Bandpass filter [0.5–60 Hz] + per-beat Z-score.
Python 3.9.17 compatible (scipy >= 1.7).
"""
import numpy as np
from scipy.signal import butter, filtfilt, firwin, lfilter, sosfilt, sosfilt_zi
from typing import Literal, Optional, Tuple


def bandpass_butterworth(
    signal: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 60.0,
    fs: float = 360.0,
    order: int = 4,
) -> np.ndarray:
    """
    Bandpass Butterworth IIR filter [lowcut, highcut] Hz.
    Dùng filtfilt (zero-phase, forward-backward) để không gây phase shift.

    Lưu ý: order=4 với bandpass tạo ra bộ lọc 8-pole thực tế.
    Butterworth rất phổ biến trong ECG processing vì maximally flat passband.

    Args:
        signal:  1D float array, ECG signal thô
        lowcut:  lower cutoff Hz  (default 0.5 — loại baseline wander)
        highcut: upper cutoff Hz  (default 60.0 — loại powerline noise)
        fs:      sampling rate Hz (MITDB = 360)
        order:   filter order     (default 4)
    Returns:
        filtered: 1D float64 array, cùng shape với signal
    """
    nyq  = fs / 2.0
    low  = lowcut  / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band', analog=False)
    return filtfilt(b, a, signal).astype(np.float64)


def bandpass_fir(
    signal: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 60.0,
    fs: float = 360.0,
    numtaps: int = 101,
) -> np.ndarray:
    """
    Bandpass FIR filter [lowcut, highcut] Hz dùng windowed-sinc (Hamming).
    FIR có linear phase tự nhiên — không cần filtfilt.
    numtaps phải lẻ để filter có độ trễ nguyên mẫu (symmetric).

    Args:
        signal:  1D float array
        lowcut:  lower cutoff Hz
        highcut: upper cutoff Hz
        fs:      sampling rate Hz
        numtaps: số taps (phải lẻ, default 101)
    Returns:
        filtered: 1D float64 array, có độ trễ (numtaps-1)//2 mẫu
                  (không ảnh hưởng vì ta chỉ dùng R-peak positions từ annotation)
    """
    assert numtaps % 2 == 1, "numtaps phải là số lẻ"
    nyq  = fs / 2.0
    b    = firwin(numtaps, [lowcut / nyq, highcut / nyq], pass_zero=False)
    return lfilter(b, 1.0, signal).astype(np.float64)


def preprocess_signal(
    signal: np.ndarray,
    filter_type: Literal['butterworth', 'fir'] = 'butterworth',
    lowcut: float = 0.5,
    highcut: float = 60.0,
    fs: float = 360.0,
    butterworth_order: int = 4,
    fir_numtaps: int = 101,
) -> np.ndarray:
    """
    Entry point duy nhất cho preprocessing signal.
    Áp dụng bandpass filter [lowcut, highcut] Hz.

    Args:
        signal:           Raw ECG signal, 1D array
        filter_type:      'butterworth' (default) hoặc 'fir'
        lowcut:           0.5 Hz
        highcut:          60.0 Hz
        fs:               360.0 Hz
        butterworth_order: 4
        fir_numtaps:      101
    Returns:
        filtered signal, 1D float64
    """
    if filter_type == 'butterworth':
        return bandpass_butterworth(signal, lowcut, highcut, fs, butterworth_order)
    elif filter_type == 'fir':
        return bandpass_fir(signal, lowcut, highcut, fs, fir_numtaps)
    else:
        raise ValueError(f"filter_type phải là 'butterworth' hoặc 'fir', got '{filter_type}'")


def zscore_normalize(window: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Per-beat Z-score normalization.
    window: 1D array (260,)  →  mean=0, std=1
    """
    mean = np.mean(window)
    std  = np.std(window)
    return (window - mean) / (std + eps)


def design_causal_sos(
    lowcut: float = 0.5,
    highcut: float = 60.0,
    fs: float = 360.0,
    order: int = 4,
) -> np.ndarray:
    """
    Thiết kế bộ lọc Butterworth bandpass dạng Second-Order Sections (SOS)
    với cùng cutoff/order/fs như baseline filtfilt.
    """
    nyq = fs / 2.0
    return butter(order, [lowcut / nyq, highcut / nyq], btype='band', analog=False, output='sos')


def bandpass_causal_sos(
    signal: np.ndarray,
    lowcut: float = 0.5,
    highcut: float = 60.0,
    fs: float = 360.0,
    order: int = 4,
    zi: Optional[np.ndarray] = None,
    init_mode: Literal['step', 'zero'] = 'step',
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bandpass Butterworth IIR nhân quả (causal) dạng SOS, hỗ trợ truyền trạng thái
    qua các block streaming (zi -> zf).

    Args:
        signal:    1D array, khối mẫu ECG thô
        lowcut:    lower cutoff Hz (default 0.5)
        highcut:   upper cutoff Hz (default 60.0)
        fs:        sampling rate Hz (default 360.0)
        order:     filter order (default 4 -> 4 sections SOS, 8-pole)
        zi:        trạng thái đầu shape (n_sections, 2); nếu None sẽ khởi tạo theo init_mode
        init_mode: 'step' dùng sosfilt_zi(sos) * signal[0]; 'zero' dùng 0
    Returns:
        (filtered, zf): filtered 1D float64, zf shape (n_sections, 2) float64
    """
    x = np.asarray(signal, dtype=np.float64)
    sos = design_causal_sos(lowcut=lowcut, highcut=highcut, fs=fs, order=order)
    if x.size == 0:
        if zi is None:
            zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
        return np.empty((0,), dtype=np.float64), zi.copy()

    if zi is None:
        if init_mode == 'step':
            zi = sosfilt_zi(sos) * float(x[0])
        elif init_mode == 'zero':
            zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
        else:
            raise ValueError(f"init_mode phải là 'step' hoặc 'zero', got '{init_mode}'")

    y, zf = sosfilt(sos, x, zi=zi)
    return y.astype(np.float64), zf.astype(np.float64)
