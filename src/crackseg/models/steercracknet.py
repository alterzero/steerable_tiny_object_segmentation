"""SteerCrackNet: a real-time encoder-decoder with steerable ridge blocks in the decoder."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .blocks import make_block


def conv_bn_relu(cin, cout, k=3, s=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def dw_sep(c):
    return nn.Sequential(conv_bn_relu(c, c, 3, groups=c), conv_bn_relu(c, c, 1))


class LitePPM(nn.Module):
    """Pyramid pooling on the deepest feature, for long-range crack context.

    Fixed-kernel average pools (DAPPM-style) plus a global pool, instead of adaptive pools to
    fixed bins: those fail ONNX/TensorRT export when the feature size isn't a multiple of the bin.
    """

    def __init__(self, cin, cout, pools=((5, 2), (9, 4))):
        super().__init__()
        self.pools = pools
        n = len(pools) + 1
        self.reduce = conv_bn_relu(cin, cout, 1)
        self.stages = nn.ModuleList(conv_bn_relu(cout, cout // n, 1) for _ in range(n))
        self.fuse = conv_bn_relu(cout + cout // n * n, cout, 1)

    def forward(self, x):
        x = self.reduce(x)
        h, w = x.shape[-2:]
        pooled = [F.avg_pool2d(x, k, s, k // 2, count_include_pad=False) for k, s in self.pools]
        pooled.append(x.mean((2, 3), keepdim=True))
        pooled = [F.interpolate(s(p), (h, w), mode="bilinear", align_corners=False) for p, s in zip(pooled, self.stages)]
        return self.fuse(torch.cat([x, *pooled], 1))


class SteerCrackNet(nn.Module):
    DEC_CH = {32: 128, 16: 128, 8: 96, 4: 64, 2: 32}

    def __init__(self, encoder="resnet18", pretrained=True, out_stride=2, context=True,
                 block="g2_ridge", block_at=(4, 8), sigmas=(1.0, 2.0), groups=4,
                 orient="double", param_source="feat", block_k=7, checkpoint_blocks=False,
                 init_gamma=0.0, post_relu=True, dec_mult: float = 1.0):
        super().__init__()
        self.checkpoint_blocks = checkpoint_blocks
        enc_aliases = {"mobilenet_v3_large": "mobilenetv3_large_100"}
        encoder = enc_aliases.get(encoder, encoder)
        self.encoder = timm.create_model(encoder, features_only=True, pretrained=pretrained)
        reds = self.encoder.feature_info.reduction()
        chs = self.encoder.feature_info.channels()
        self.reds = reds

        def _dec_ch(r: int) -> int:
            base = self.DEC_CH[r]
            if dec_mult == 1.0:
                return base
            align = max(8, groups)
            return max(align, int(round(base * dec_mult / align)) * align)

        top = reds[-1]
        c_top = _dec_ch(top)
        self.top = LitePPM(chs[-1], c_top) if context else conv_bn_relu(chs[-1], c_top, 1)

        self.levels = [r for r in reversed(reds[:-1]) if r >= out_stride]
        self.lateral, self.reduce, self.refine, self.blocks = (nn.ModuleDict() for _ in range(4))
        prev = c_top
        for r in self.levels:
            c = _dec_ch(r)
            ch_in = chs[reds.index(r)]
            self.lateral[str(r)] = conv_bn_relu(ch_in, c, 1)
            self.reduce[str(r)] = conv_bn_relu(prev, c, 1)
            self.refine[str(r)] = dw_sep(c)
            blk = (make_block(block, c, sigmas, groups, orient, param_source, block_k,
                              init_gamma=init_gamma, post_relu=post_relu)
                   if r in block_at else None)
            if blk is not None:
                self.blocks[str(r)] = blk
            prev = c
        self.head = nn.Sequential(conv_bn_relu(prev, prev, 3), nn.Conv2d(prev, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        feats = self.encoder(x)
        by_red = dict(zip(self.reds, feats))
        y = self.top(feats[-1])
        for r in self.levels:
            lat = by_red[r]
            y = F.interpolate(self.reduce[str(r)](y), size=lat.shape[-2:], mode="bilinear", align_corners=False)
            y = self.refine[str(r)](y + self.lateral[str(r)](lat))
            if str(r) in self.blocks:
                blk = self.blocks[str(r)]
                if self.checkpoint_blocks and self.training:
                    # recompute the block in backward instead of storing its intermediates
                    y = checkpoint(blk, y, x, use_reentrant=False)
                else:
                    y = blk(y, x)
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)

    def thetas(self):
        """Last predicted orientation maps per decoder stride, for visualisation (E9)."""
        out = {}
        for r, blk in self.blocks.items():
            op = blk.op.a if hasattr(blk.op, "a") else blk.op
            if getattr(op, "last_theta", None) is not None:
                out[int(r)] = op.last_theta
        return out

    def c2s2(self):
        """Differentiable (cos 2*theta, sin 2*theta) per decoder stride, for structure-tensor supervision."""
        out = {}
        for r, blk in self.blocks.items():
            op = blk.op.a if hasattr(blk.op, "a") else blk.op
            if getattr(op, "last_c2s2", None) is not None:
                out[int(r)] = op.last_c2s2
        return out
