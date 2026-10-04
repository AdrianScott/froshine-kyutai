from transformers import MoonshineForConditionalGeneration, AutoProcessor
import torch
import soundfile as sf  # Install with: pip install soundfile

device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = MoonshineForConditionalGeneration.from_pretrained(
    'UsefulSensors/moonshine-tiny'
).to(device).to(torch_dtype)
processor = AutoProcessor.from_pretrained('UsefulSensors/moonshine-tiny')

def transcribe_audio(file_path):
    # Load audio file and resample to 16kHz
    audio_array, sampling_rate = sf.read(file_path)

    inputs = processor(
        audio_array,
        return_tensors="pt",
        sampling_rate=sampling_rate
    ).to(device, torch_dtype)

    # Calculate dynamic max_length
    seq_lens = inputs.attention_mask.sum(dim=-1)
    token_limit_factor = 6.5 / processor.feature_extractor.sampling_rate
    max_length = int((seq_lens * token_limit_factor).max().item())

    # generated_ids = model.generate(**inputs, max_length=max_length)
    generated_ids = model.generate(
    **inputs,
    max_length=max_length,
    num_beams=2,  # Reduced from default 5
    early_stopping=True
)
    return processor.decode(generated_ids[0], skip_special_tokens=True)

if __name__ == "__main__":
    text = transcribe_audio("input.wav")
    print(text.strip())
