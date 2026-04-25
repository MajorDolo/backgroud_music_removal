import torch
from model.model import MSHybridNet


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(args):
    return MSHybridNet(
        channels=1,
        enc_kernel_size=args.get("enc_kernel_size", 16),
        enc_stride=args.get("enc_stride", 8),
        enc_features=args.get("features", 128),
        num_blocks=args.get("num_blocks", 4),
        tcn_hidden_channels=args.get("tcn_hidden_channels", 256),
        tcn_kernel_size=args.get("tcn_kernel_size", 3),
        tcn_layers_per_block=args.get("tcn_layers_per_block", 8),
        tcn_dilation_base=args.get("tcn_dilation_base", 2),
        conformer_dim=args.get("conformer_dim", 128),
        conformer_heads=args.get("conformer_heads", 4),
        conformer_kernel_size=args.get("conformer_kernel_size", 31),
        conformer_ffn_expansion=args.get("conformer_ffn_expansion", 4),
        conformer_dropout=args.get("conformer_dropout", 0.1),
    )


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    model = build_model(args).to(device)
    state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    return model, args
