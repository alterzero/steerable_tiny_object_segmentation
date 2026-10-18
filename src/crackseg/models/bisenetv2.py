"""BiSeNetV2 (Yu et al., IJCV 2021), binary output. Auxiliary heads are omitted for a single training recipe."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(cin, cout, k=3, s=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    return nn.Sequential(*layers, nn.ReLU(inplace=True)) if act else nn.Sequential(*layers)


class DetailBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 64, s=2), cbr(64, 64),
                                 cbr(64, 64, s=2), cbr(64, 64), cbr(64, 64),
                                 cbr(64, 128, s=2), cbr(128, 128), cbr(128, 128))

    def forward(self, x):
        return self.net(x)


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = cbr(3, 16, s=2)
        self.left = nn.Sequential(cbr(16, 8, 1), cbr(8, 16, s=2))
        self.right = nn.MaxPool2d(3, 2, 1)
        self.fuse = cbr(32, 16)

    def forward(self, x):
        x = self.conv(x)
        return self.fuse(torch.cat([self.left(x), self.right(x)], 1))


class GE(nn.Module):
    def __init__(self, cin, cout, stride=1, e=6):
        super().__init__()
        mid = cin * e
        self.conv1 = cbr(cin, cin)
        if stride == 1:
            self.dw = cbr(cin, mid, groups=cin, act=False)
            self.short = None
        else:
            self.dw = nn.Sequential(cbr(cin, mid, s=2, groups=cin, act=False), cbr(mid, mid, groups=mid, act=False))
            self.short = nn.Sequential(cbr(cin, cin, s=2, groups=cin, act=False), cbr(cin, cout, 1, act=False))
        self.conv2 = cbr(mid, cout, 1, act=False)

    def forward(self, x):
        y = self.conv2(self.dw(self.conv1(x)))
        return F.relu(y + (x if self.short is None else self.short(x)))


class CE(nn.Module):
    def __init__(self, c=128):
        super().__init__()
        self.bn = nn.BatchNorm2d(c)
        self.gap_conv = cbr(c, c, 1)
        self.last = cbr(c, c)

    def forward(self, x):
        g = self.gap_conv(self.bn(x.mean((2, 3), keepdim=True)))
        return self.last(x + g)


class SemanticBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Stem()
        self.s3 = nn.Sequential(GE(16, 32, 2), GE(32, 32))
        self.s4 = nn.Sequential(GE(32, 64, 2), GE(64, 64))
        self.s5 = nn.Sequential(GE(64, 128, 2), GE(128, 128), GE(128, 128), GE(128, 128), CE(128))

    def forward(self, x):
        return self.s5(self.s4(self.s3(self.stem(x))))


class BGA(nn.Module):
    def __init__(self, c=128):
        super().__init__()
        self.l1 = nn.Sequential(cbr(c, c, groups=c, act=False), nn.Conv2d(c, c, 1, bias=False))
        self.l2 = nn.Sequential(cbr(c, c, s=2, act=False), nn.AvgPool2d(3, 2, 1))
        self.r1 = cbr(c, c, act=False)
        self.r2 = nn.Sequential(cbr(c, c, groups=c, act=False), nn.Conv2d(c, c, 1, bias=False))
        self.out = cbr(c, c)

    def forward(self, d, s):
        size = d.shape[-2:]
        left = self.l1(d) * torch.sigmoid(F.interpolate(self.r1(s), size, mode="bilinear", align_corners=False))
        right = self.l2(d) * torch.sigmoid(self.r2(s))
        return self.out(left + F.interpolate(right, size, mode="bilinear", align_corners=False))


class BiSeNetV2(nn.Module):
    def __init__(self, mid=256):
        super().__init__()
        self.detail, self.semantic, self.bga = DetailBranch(), SemanticBranch(), BGA()
        self.head = nn.Sequential(cbr(128, mid), nn.Conv2d(mid, 1, 1))

    def forward(self, x):
        y = self.head(self.bga(self.detail(x), self.semantic(x)))
        return F.interpolate(y, x.shape[-2:], mode="bilinear", align_corners=False)
