# Height-from-photo network (shared by the training notebook and the app).
# A U-Net with a ResNet34 encoder: overhead RGB photo -> food height above the plate in cm, per pixel.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class HeightNet(nn.Module):
    """Any input size works (the decoder resizes to each skip connection). Output: B x H x W heights in cm (>= 0)."""

    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision
        enc = None
        if pretrained:
            try:
                enc = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.DEFAULT)
            except Exception as e:  # no internet: train from scratch (much worse)
                print(f'ImageNet weights unavailable ({e}); the encoder starts from scratch.')
        if enc is None:
            enc = torchvision.models.resnet34(weights=None)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)              # 1/2, 64 channels
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4   # 1/4..1/32
        self.up4, self.up3 = _Up(512, 256, 256), _Up(256, 128, 128)
        self.up2, self.up1 = _Up(128, 64, 64), _Up(64, 64, 64)
        self.head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        d = self.up1(self.up2(self.up3(self.up4(s4, s3), s2), s1), s0)
        d = F.interpolate(d, size=size, mode='bilinear', align_corners=False)
        return F.softplus(self.head(d)).squeeze(1)


def to_tensor(rgb_uint8, device):
    """HxWx3 uint8 RGB (or BxHxWx3) -> normalised float tensor Bx3xHxW."""
    x = torch.as_tensor(np.ascontiguousarray(rgb_uint8), device=device)
    if x.dim() == 3:
        x = x[None]
    x = x.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_height_model(path, device='cpu'):
    ck = torch.load(path, map_location=device, weights_only=False)
    net = HeightNet(pretrained=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
    return net.to(device).eval(), ck


@torch.no_grad()
def predict_height_cm(net, ck, img_rgb, cm_per_px, device='cpu'):
    """Height map (cm) for a photo whose plate-level scale is cm_per_px. The photo is resized so one pixel
    covers the same ground distance as in training (ck['cm_per_px']), predicted, and resized back."""
    import cv2
    h, w = img_rgb.shape[:2]
    f = cm_per_px / ck['cm_per_px']
    nh, nw = max(32, round(h * f)), max(32, round(w * f))
    small = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    pred = net(to_tensor(small, device))[0].float().cpu().numpy()
    return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
