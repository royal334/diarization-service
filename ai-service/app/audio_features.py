import librosa
import numpy as np

def extract_audio_features(audio_path, start, end):
    y, sr = librosa.load(
        audio_path,
        sr=None,
        offset=start,
        duration=end - start
    )

    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    rms = np.mean(librosa.feature.rms(y=y))

    return {
        "spectral_centroid": spectral_centroid,
        "zcr": zcr,
        "rms": rms
    }


def is_music(features):
    return (
        features["spectral_centroid"] > 2500 and
        features["zcr"] > 0.1 and
        features["rms"] > 0.02
    )
