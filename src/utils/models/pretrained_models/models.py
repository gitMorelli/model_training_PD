import os

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import yaml
from torch import nn

from src.utils.image_processing import get_mu_std, get_transforms
from src.utils.pd_pretrain.pdhw.blocks import ink_mask, masked_spatial_mean
from src.utils.pd_pretrain.pdhw.cnn import ConvEncoder


SOURCE_PATH = "/home/a_morelli/models/model_training_logs/pre_trained_models/unsupervised"
mapping_conv_encoder = {
    ("dae", 128): "DenoisingAE_128px/version_9/checkpoints/epoch=9-step=41925.ckpt",
    ("dae", 32): "DenoisingAE_32px/version_1/checkpoints/epoch=9-step=41925.ckpt",
    ("cvae", 128): None,  # Set this to the CVAE checkpoint when available.
}


def _process_name(name):
    """Parse a model name such as ConvEncoder_dae_128."""
    parts = name.split("_")
    if parts[0] != "ConvEncoder":
        raise ValueError(f"Invalid ConvEncoder name: {name}")
    if len(parts) == 3:
        return parts[1], int(parts[2]), "original"
    if len(parts) == 4:
        return parts[1], int(parts[2]), parts[3]
    raise ValueError(f"Invalid ConvEncoder name: {name}")


def _checkpoint_path(pretraining_mode, input_size):
    relative_path = mapping_conv_encoder.get((pretraining_mode, input_size))
    if not relative_path:
        raise ValueError(f"No checkpoint configured for {pretraining_mode} at {input_size}px.")
    return os.path.join(SOURCE_PATH, pretraining_mode, relative_path)


def _load_preprocessing_params(
    path, keys=("norm_mu", "norm_std", "custom_transform"), section="experiment"
):
    """Read each setting from the YAML section, falling back to the top level."""
    config_path = os.path.join(path, "config.yaml") if os.path.isdir(path) else path
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}

    node = cfg
    for part in section.split("."):
        node = (node or {}).get(part) or {}

    values = []
    for key in keys:
        if key in node:
            values.append(node[key])
        elif key in cfg:
            values.append(cfg[key])
        else:
            raise KeyError(f"Missing {key!r} in section {section!r} or top level of {config_path}")
    return tuple(values)


class DAEFeatureExtractor(nn.Module):
    """Pool a DAE latent into global, ink-region, and optional spatial features."""

    GRID_SIZES = {"original": None, "4x4": 4, "8x8": 8}

    def __init__(self, mode: str = "original"):
        super().__init__()
        if mode not in self.GRID_SIZES:
            raise ValueError(f"Unknown extractor {mode!r}. Choose from {tuple(self.GRID_SIZES)}.")
        self.grid_size = self.GRID_SIZES[mode]

    def out_dim(self, latent_channels: int) -> int:
        grid_cells = self.grid_size ** 2 if self.grid_size is not None else 0
        return latent_channels * (2 + grid_cells)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        features = [z.mean(dim=(2, 3)), masked_spatial_mean(z, ink_mask(x))]
        if self.grid_size is not None:
            grid = F.adaptive_avg_pool2d(z, (self.grid_size, self.grid_size))
            features.append(grid.flatten(1))
        return torch.cat(features, dim=1)


class ConvEncoderWrapper(nn.Module):
    def __init__(
        self, encoder: nn.Module, unsup_modality: str = "dae",
        extraction_module: nn.Module = None, out_dim=None, input_size=None,
    ):
        super().__init__()
        self.encoder = encoder
        self.unsup_modality = unsup_modality
        if unsup_modality == "dae" and extraction_module is None:
            extraction_module = DAEFeatureExtractor()
        self.extraction_module = extraction_module
        self.out_dim = out_dim
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_size is not None and x.shape[-1] != self.input_size:
            raise ValueError(f"Encoder was pretrained on {self.input_size}px, got {x.shape[-1]}px.")
        z = self.encoder(x)
        if self.unsup_modality == "dae":
            return self.extraction_module(z, x)
        if self.unsup_modality == "cvae":
            return self.extraction_module(z.flatten(1)).chunk(2, dim=1)[0]
        raise ValueError(f"Unsupported unsupervised modality: {self.unsup_modality}")


def _load_conv_encoder_from_ckpt(pretraining_mode, ckpt_path, pretrained=True, extractor="original"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]
    sd = ckpt["state_dict"]

    def sub_state(prefix):
        return {key[len(prefix):]: value for key, value in sd.items() if key.startswith(prefix)}

    if pretraining_mode == "dae":
        latent_channels = hp["latent_channels"]
        extraction = DAEFeatureExtractor(extractor)
        out_dim = extraction.out_dim(latent_channels)
    elif pretraining_mode == "cvae":
        if extractor != "original":
            raise ValueError("The CVAE supports only extractor='original'.")
        latent_channels = 32
        weight = sd["ema.module.to_stats.weight"]
        extraction = nn.Linear(weight.shape[1], weight.shape[0])
        out_dim = hp["z_dim"]
    else:
        raise ValueError(f"Unsupported pretraining mode: {pretraining_mode}")

    encoder = ConvEncoder(hp["channels"], hp["blocks_per_stage"], latent_channels, hp["dropout"])
    if pretrained:
        encoder.load_state_dict(sub_state("ema.module.encoder."))
        if pretraining_mode == "cvae":
            extraction.load_state_dict(sub_state("ema.module.to_stats."))

    return encoder, extraction, out_dim, hp.get("image_size")


def get_ConvEncoder(
    name: str = "ConvEncoder_dae_128",
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    """Build the encoder. Set pretrained=True to load the trained EMA weights."""
    pretraining_mode, input_size, extractor = _process_name(name) #extractor: original (with the standard name or with ConvEncoder_dae_128_original), 
    #4x4 with ConvEncoder_dae_128_4x4, 8x8
    ckpt_path = _checkpoint_path(pretraining_mode, input_size)
    encoder, extraction, out_dim, ckpt_size = _load_conv_encoder_from_ckpt(
        pretraining_mode, ckpt_path, pretrained=pretrained, extractor=extractor
    )
    return ConvEncoderWrapper(
        encoder, pretraining_mode, extraction, out_dim, input_size=ckpt_size or input_size
    )


def get_ConvEncoder_transforms(name, **kwargs) -> transforms.Compose:
    """Build the image transform saved for the selected pretraining run."""
    pretraining_mode, input_size, extractor = _process_name(name)
    ckpt_path = _checkpoint_path(pretraining_mode, input_size)
    run_dir = os.path.dirname(os.path.dirname(ckpt_path))
    norm_mu, norm_std, custom_transform = _load_preprocessing_params(run_dir)
    exp_params = {
        "input_size": input_size,
        "num_channels": 1,
        "norm_mu": norm_mu,
        "norm_std": norm_std,
        "custom_transform": custom_transform,
    }
    exp_params["norm_mu"], exp_params["norm_std"] = get_mu_std(exp_params)
    return get_transforms(exp_params, None)
