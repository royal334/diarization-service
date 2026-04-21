import soundfile as sf
import torch
from app import diarization_pipeline


def diarize(audio_path: str):
    # Load audio using soundfile
    waveform, sample_rate = sf.read(audio_path)
    
    # Convert to PyTorch tensor
    waveform = torch.from_numpy(waveform).float()
    
    # Ensure it's 2D: (channels, samples)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)  # Add channel dimension
    else:
        waveform = waveform.T  # Transpose to (channels, samples)
    
    # Create audio dictionary
    # Convert to the format pyannote expects
    audio_dict = {
        "waveform": waveform,  
        "sample_rate": sample_rate
    }
    diarization = diarization_pipeline(audio_dict)

    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "speaker": speaker,
            "start": turn.start,
            "end": turn.end
        })

    return segments
