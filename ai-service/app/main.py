from fastapi import FastAPI, UploadFile, File
from app.diarization import diarize
from app.transcription import transcribe
from app.segment_classify import classify_segment

app = FastAPI()

# @app.post("/process")
# async def process_audio(file: UploadFile = File(...)):
#     audio_path = f"temp_{file.filename}"

#     with open(audio_path, "wb") as f:
#         f.write(await file.read())

#     speakers = diarize(audio_path)
#     transcript = transcribe(audio_path)

#     return {
#         "speakers": speakers,
#         "transcript": transcript
#     }

@app.post("/process")
def process_audio(payload: dict):
    audio_path = payload["audio_path"]

    diarization_segments = diarize(audio_path)
    transcript_segments = transcribe(audio_path)

    results = []

    for seg in transcript_segments:
        classified = classify_segment(
            audio_path=audio_path,
            text=seg["text"],
            diarization=diarization_segments,
            start=seg["start"],
            end=seg["end"]
        )
        results.append(classified)

    return {
        "segments": results
    }


@app.get("/")
async def root():
    return {"message": "Hello World"}

