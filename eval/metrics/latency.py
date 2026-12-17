import numpy as np


def rtf(latencies_ms: list[float], durations_s: list[float]) -> float:
    total = sum(durations_s)
    return (sum(latencies_ms) / 1000) / total if total else 0.0


def percentiles(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"p50": 0.0, "p95": 0.0}
    return {
        "p50": float(np.percentile(latencies_ms, 50)),
        "p95": float(np.percentile(latencies_ms, 95)),
    }
