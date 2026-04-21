from app import whisper_model

# def transcribe(audio_path: str):
#     result = whisper_model.transcribe(audio_path)
#     return result["segments"]

def transcribe(audio_path: str):
    result = whisper_model.transcribe(
        audio_path,
        word_timestamps=True,
        verbose=False
    )

    segments = []

    for seg in result["segments"]:
        segments.append({
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip()
        })

    return segments
