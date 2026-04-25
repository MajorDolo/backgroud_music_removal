import torch

from tools.inference import run_inference
from tools.model_loader import get_device, load_model


MODEL_PATH = "model/best_model.pth"


def main():
    device = get_device()
    model, args = load_model(MODEL_PATH, device)

    sample_rate = args.get("sr", 8000)
    dummy_audio = torch.randn(1, 1, sample_rate)

    speech, music, _ = run_inference(model, dummy_audio, device)

    print("speech:", speech.shape)
    print("music:", music.shape)


if __name__ == "__main__":
    main()
