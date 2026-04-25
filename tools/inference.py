import torch


def run_inference(model, mixture_waveform, device):
    model.eval()

    if mixture_waveform.ndim == 1:
        mixture_waveform = mixture_waveform.unsqueeze(0).unsqueeze(0)
    elif mixture_waveform.ndim == 2:
        mixture_waveform = mixture_waveform.unsqueeze(0)

    mixture_waveform = mixture_waveform.to(device)

    with torch.no_grad():
        sources, reconstructed_mix = model(mixture_waveform)

    speech = sources[:, 0]
    music = sources[:, 1]

    return speech.cpu(), music.cpu(), reconstructed_mix.cpu()
