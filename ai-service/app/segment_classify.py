from app.audio_features import extract_audio_features, is_music

CHOIR_KEYWORDS = ["hallelujah", "amen", "chorus", "praise"]

def has_multiple_speakers(diarization, start, end):
    speakers = set()

    for seg in diarization:
        if seg["start"] <= end and seg["end"] >= start:
            speakers.add(seg["speaker"])

    return len(speakers) > 1


def classify_segment(audio_path, text, diarization, start, end):
    confidence = 0.0

    # 1️⃣ Speaker overlap
    if has_multiple_speakers(diarization, start, end):
        confidence += 0.5

    # 2️⃣ Audio music features
    features = extract_features(audio_path, start, end)
    if is_music(features):
        confidence += 0.4

    # 3️⃣ Text confirmation
    if any(k in text.lower() for k in CHOIR_KEYWORDS):
        confidence += 0.2

    confidence = min(confidence, 1.0)

    label = "choir" if confidence >= 0.6 else "preacher"

    return {
        "start": start,
        "end": end,
        "label": label,
        "confidence": round(confidence, 2)
    }
