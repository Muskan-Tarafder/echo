from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.signal import istft, stft

from echo.scene.schema import Scene

ScoreFn = Callable[[np.ndarray], float]
ALERT_TYPES_WITH_MAPS = ("deepfake", "env_mismatch")


def occlusion_saliency(
    audio: np.ndarray,
    sr: int,
    score_fn: ScoreFn,
    n_fft: int = 512,
    patch_frames: int = 8,
    patch_bins: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, spec = stft(audio, fs=sr, nperseg=n_fft)
    base = score_fn(audio)
    heat = np.zeros(spec.shape)
    for f0 in range(0, spec.shape[0], patch_bins):
        for t0 in range(0, spec.shape[1], patch_frames):
            masked = spec.copy()
            masked[f0 : f0 + patch_bins, t0 : t0 + patch_frames] = 0
            _, wave = istft(masked, fs=sr, nperseg=n_fft)
            wave = np.resize(wave, len(audio)).astype(np.float32)
            drop = max(0.0, base - score_fn(wave))
            heat[f0 : f0 + patch_bins, t0 : t0 + patch_frames] = drop
    peak = heat.max()
    return (heat / peak if peak > 0 else heat), times, freqs


def save_png(
    heat: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    path: str | Path,
    offset: float = 0.0,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 3))
    axis.imshow(
        heat,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[offset + times[0], offset + times[-1], freqs[0], freqs[-1]],
    )
    axis.set_xlabel("seconds")
    axis.set_ylabel("Hz")
    figure.tight_layout()
    figure.savefig(target, dpi=100)
    plt.close(figure)


def attach_saliency(
    scene: Scene,
    audio: np.ndarray,
    sr: int,
    score_fns: dict[str, ScoreFn],
    out_dir: str | Path,
) -> Scene:
    alerts = []
    for alert in scene.alerts:
        fn = score_fns.get(alert.type)
        if fn is None or alert.type not in ALERT_TYPES_WITH_MAPS:
            alerts.append(alert)
            continue
        start, end = int(alert.t[0] * sr), int(alert.t[1] * sr)
        heat, times, freqs = occlusion_saliency(audio[start:end], sr, fn)
        name = f"saliency/{scene.clip_id}_{alert.id}.png"
        save_png(heat, times, freqs, Path(out_dir) / name, offset=alert.t[0])
        evidence = alert.evidence.model_copy(update={"saliency": name})
        alerts.append(alert.model_copy(update={"evidence": evidence}))
    return scene.model_copy(update={"alerts": alerts})
