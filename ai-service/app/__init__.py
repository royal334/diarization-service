import os
from dotenv import load_dotenv
from pyannote.audio import Pipeline
import whisper

load_dotenv()

print("🔁 Loading AI models...")

diarization_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=os.getenv("HF_TOKEN"))

whisper_model = whisper.load_model("base")

print("✅ AI models loaded")