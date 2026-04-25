from io import BytesIO
import wave
import torch
import torch.nn.functional as F

def load_audio(file_obj, target_sample_rate):
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    with wave.open(file_obj, "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width == 2:
        dtype = torch.int16
        scale = 32768.0
    elif sample_width == 4:
        dtype = torch.int32
        scale = 2147483648.0
    else:
        raise ValueError("Only 16-bit or 32-bit PCM WAV files are supported.")

    waveform = torch.frombuffer(frames, dtype=dtype).float() / scale
    waveform = waveform.reshape(-1, channels).transpose(0, 1)

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != target_sample_rate:
        new_length = int(waveform.shape[-1] * target_sample_rate / sample_rate)
        waveform = F.interpolate(
            waveform.unsqueeze(0),
            size=new_length,
            mode="linear",
            align_corners=False,
        ).squeeze(0)

    return waveform

def to_audio_tensor(tensor):
    if tensor.ndim == 4:
        tensor = tensor[0, 0]
    elif tensor.ndim == 3:
        tensor = tensor[0]
    elif tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)

    if tensor.ndim != 2:
        tensor = tensor.reshape(1, -1)

    max_val = torch.max(torch.abs(tensor))
    if max_val > 0.999:
        tensor = tensor / (max_val * 1.05)

    return tensor

def to_wav_bytes(tensor, sample_rate):
    tensor = to_audio_tensor(tensor)
    tensor = torch.clamp(tensor, -1.0, 1.0)
    pcm = (tensor.squeeze(0) * 32767).to(torch.int16).numpy().tobytes()

    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)

    buffer.seek(0)
    return buffer.getvalue()
