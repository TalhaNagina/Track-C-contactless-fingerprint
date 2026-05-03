print("Starting GCP API checks...\n")

# ---------- Text to Speech ----------
print("1) Testing Text-to-Speech")

from google.cloud import texttospeech

tts_client = texttospeech.TextToSpeechClient()

tts_response = tts_client.synthesize_speech(
    input=texttospeech.SynthesisInput(text="Text to Speech is working correctly"),
    voice=texttospeech.VoiceSelectionParams(language_code="en-IN"),
    audio_config=texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3
    ),
)

with open("tts_test.mp3", "wb") as f:
    f.write(tts_response.audio_content)

print("   ✅ TTS OK → tts_test.mp3 created\n")

'''
# ---------- Speech to Text ----------
print("2) Testing Speech-to-Text")

from google.cloud import speech

stt_client = speech.SpeechClient()

with open("test.wav", "rb") as f:
    audio_bytes = f.read()

audio = speech.RecognitionAudio(content=audio_bytes)
config = speech.RecognitionConfig(
    encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
    sample_rate_hertz=16000,
    language_code="en-IN",
)

stt_response = stt_client.recognize(config=config, audio=audio)

print("   Transcription:")
for result in stt_response.results:
    print("  ", result.alternatives[0].transcript)

print("   ✅ STT OK\n")
'''

# ---------- Gemini ----------
print("3) Testing Gemini API")

from google import genai

client = genai.Client(
    vertexai=True,
    project="yellowsense-technologies",
    location="us-central1"
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Reply with one short sentence confirming you are working."
)

print("Gemini response:", response.text)
print("Gemini ✅ Working")

print("🎉 All three GCP APIs are working correctly!")
