"""Model registry.

    steercracknet                 ours (options under cfg.model)
    bisenetv2                     real-time two-branch baseline
    smp:<Arch>:<encoder>          any segmentation_models_pytorch model, e.g.
                                  smp:Unet:resnet18, smp:DeepLabV3Plus:mobilenet_v2,
                                  smp:Segformer:mit_b0, smp:Linknet:resnet18, smp:FPN:resnet18
External models (PIDNet, DDRNet, DeepCrack, ...) are trained in their own repos on our split
files and scored with tools/evaluate.py --pred-dir, so all metrics come from one implementation.
"""
from .bisenetv2 import BiSeNetV2
from .blocks import BLOCK_KINDS, make_block
from .hrsegnet import HrSegNet
from .steercracknet import SteerCrackNet


def build_model(mcfg: dict):
    name = mcfg["name"]
    pretrained = mcfg.get("pretrained", True)
    if name == "steercracknet":
        return SteerCrackNet(
            encoder=mcfg.get("encoder", "resnet18"), pretrained=pretrained,
            out_stride=mcfg.get("out_stride", 2), context=mcfg.get("context", True),
            block=mcfg.get("block", "g2_ridge"), block_at=tuple(mcfg.get("block_at", (4, 8))),
            sigmas=tuple(mcfg.get("sigmas", (1.0, 2.0))), groups=mcfg.get("groups", 4),
            orient=mcfg.get("orient", "double"), param_source=mcfg.get("param_source", "feat"),
            block_k=mcfg.get("block_k", 7), checkpoint_blocks=mcfg.get("checkpoint_blocks", False),
            init_gamma=float(mcfg.get("init_gamma", 0.0)),
            post_relu=bool(mcfg.get("post_relu", True)),
            dec_mult=float(mcfg.get("dec_mult", 1.0)))
    if name == "bisenetv2":
        return BiSeNetV2()
    if name == "hrsegnet" or name.startswith("hrsegnet_b"):
        base = int(name.split("_b")[1]) if "_b" in name else int(mcfg.get("base", 48))
        return HrSegNet(base=base, aux_weight=float(mcfg.get("aux_weight", 0.0)))
    if name.startswith("smp:"):
        import segmentation_models_pytorch as smp
        _, arch, encoder = name.split(":")
        return getattr(smp, arch)(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                                  in_channels=3, classes=1)
    raise ValueError(f"unknown model {name}")


__all__ = ["build_model", "SteerCrackNet", "BiSeNetV2", "HrSegNet", "make_block", "BLOCK_KINDS"]
