"""HrSegNet (Li et al., Automation in Construction 2023), ported 1-to-1 from the authors' PaddleSeg implementation.

Supports `base` in {16, 32, 48, 64} (default 48 for HrSegNet-B48) and optional deep supervision
(`aux_weight > 0` activates the two auxiliary heads at SegBlock 1 and 2 during training).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegBlock(nn.Module):
    def __init__(self, base: int = 48, stage_index: int = 1):
        super().__init__()
        self.h_conv1 = nn.Sequential(
            nn.Conv2d(base, base, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        self.h_conv2 = nn.Sequential(
            nn.Conv2d(base, base, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        self.h_conv3 = nn.Sequential(
            nn.Conv2d(base, base, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )

        ch = base * int(math.pow(2, stage_index))
        if stage_index == 1:
            self.l_conv1 = nn.Sequential(
                nn.Conv2d(base, ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            )
        elif stage_index == 2:
            self.l_conv1 = nn.Sequential(
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=False),
                nn.Conv2d(base, ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            )
        elif stage_index == 3:
            self.l_conv1 = nn.Sequential(
                nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=False),
                nn.Conv2d(base, ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            )
        else:
            raise ValueError("stage_index must be 1, 2 or 3")

        self.l_conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        self.l_conv3 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )

        self.l2h_conv1 = nn.Conv2d(ch, base, kernel_size=1, stride=1, padding=0)
        self.l2h_conv2 = nn.Conv2d(ch, base, kernel_size=1, stride=1, padding=0)
        self.l2h_conv3 = nn.Conv2d(ch, base, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[2:]
        out_h1 = self.h_conv1(x)
        out_l1 = self.l_conv1(x)
        out_l1_i = F.interpolate(out_l1, size=size, mode="bilinear", align_corners=True)
        out_hl1 = self.l2h_conv1(out_l1_i) + out_h1

        out_h2 = self.h_conv2(out_hl1)
        out_l2 = self.l_conv2(out_l1)
        out_l2_i = F.interpolate(out_l2, size=size, mode="bilinear", align_corners=True)
        out_hl2 = self.l2h_conv2(out_l2_i) + out_h2

        out_h3 = self.h_conv3(out_hl2)
        out_l3 = self.l_conv3(out_l2)
        out_l3_i = F.interpolate(out_l3, size=size, mode="bilinear", align_corners=True)
        out_hl3 = self.l2h_conv3(out_l3_i) + out_h3
        return out_hl3


class SegHead(nn.Module):
    def __init__(self, inplanes: int, interplanes: int, outplanes: int = 1, aux_head: bool = False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.relu = nn.ReLU(inplace=True)
        if aux_head:
            self.con_bn_relu = nn.Sequential(
                nn.Conv2d(inplanes, interplanes, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(interplanes),
                nn.ReLU(inplace=True),
            )
        else:
            self.con_bn_relu = nn.Sequential(
                nn.ConvTranspose2d(
                    inplanes, interplanes, kernel_size=3, stride=2, padding=1, output_padding=1
                ),
                nn.BatchNorm2d(interplanes),
                nn.ReLU(inplace=True),
            )
        self.conv = nn.Conv2d(interplanes, outplanes, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(x)
        x = self.relu(x)
        x = self.con_bn_relu(x)
        return self.conv(x)


class HrSegNet(nn.Module):
    def __init__(self, in_channels: int = 3, base: int = 48, out_channels: int = 1, aux_weight: float = 0.0):
        super().__init__()
        self.base = base
        self.aux_weight = float(aux_weight)
        self._aux_logits: list[torch.Tensor] = []

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, base // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base // 2),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(base // 2, base, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )

        self.seg1 = SegBlock(base=base, stage_index=1)
        self.seg2 = SegBlock(base=base, stage_index=2)
        self.seg3 = SegBlock(base=base, stage_index=3)

        if self.aux_weight > 0:
            self.aux_head1 = SegHead(inplanes=base, interplanes=base, outplanes=out_channels, aux_head=True)
            self.aux_head2 = SegHead(inplanes=base, interplanes=base, outplanes=out_channels, aux_head=True)
        self.head = SegHead(inplanes=base, interplanes=base, outplanes=out_channels, aux_head=False)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        stem1_out = self.stage1(x)
        stem2_out = self.stage2(stem1_out)
        hrseg1_out = self.seg1(stem2_out)
        hrseg2_out = self.seg2(hrseg1_out)
        hrseg3_out = self.seg3(hrseg2_out)
        last_out = F.interpolate(self.head(hrseg3_out), size=(h, w), mode="bilinear", align_corners=True)

        if self.training and self.aux_weight > 0:
            aux1 = F.interpolate(self.aux_head1(hrseg1_out), size=(h, w), mode="bilinear", align_corners=True)
            aux2 = F.interpolate(self.aux_head2(hrseg2_out), size=(h, w), mode="bilinear", align_corners=True)
            self._aux_logits = [aux1, aux2]
        else:
            self._aux_logits = []
        return last_out

