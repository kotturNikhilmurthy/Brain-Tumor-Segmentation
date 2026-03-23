import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class PyramidConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 5, padding=2)
        self.conv3 = nn.Conv2d(in_channels, out_channels, 7, padding=3)
        self.fuse = nn.Conv2d(out_channels * 3, out_channels, 1)

    def forward(self, x):
        c1 = self.conv1(x)
        c2 = self.conv2(x)
        c3 = self.conv3(x)
        return self.fuse(torch.cat([c1, c2, c3], dim=1))

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

class BottleneckRefiner(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return x + self.conv(x)

class AttDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.att = AttentionGate(F_g=out_channels, F_l=skip_channels, F_int=out_channels // 2)
        self.conv = PyramidConv2d(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        skip = self.att(g=x, x=skip)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class HybridDenseSwin(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()
        # Backbone: DenseNet121
        densenet = models.densenet121(weights='IMAGENET1K_V1')
        self.encoder = densenet.features
        
        self.bottleneck = BottleneckRefiner(1024)
        
        self.dec4 = AttDecoderBlock(1024, 1024, 512)
        self.dec3 = AttDecoderBlock(512, 512, 256)
        self.dec2 = AttDecoderBlock(256, 256, 128)
        self.dec1 = AttDecoderBlock(128, 64, 64)
        
        self.final = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.Conv2d(32, num_classes, 1)
        )

    def forward(self, x):
        # Encoder
        x0 = self.encoder.conv0(x)
        x0 = self.encoder.norm0(x0)
        x0 = self.encoder.relu0(x0) # 64, 112, 112
        
        x1 = self.encoder.pool0(x0)
        x1 = self.encoder.denseblock1(x1) # 256, 56, 56
        
        x2 = self.encoder.transition1(x1)
        x2 = self.encoder.denseblock2(x2) # 512, 28, 28
        
        x3 = self.encoder.transition2(x2)
        x3 = self.encoder.denseblock3(x3) # 1024, 14, 14
        
        x4 = self.encoder.transition3(x3)
        x4 = self.encoder.denseblock4(x4)
        x4 = self.encoder.norm5(x4) # 1024, 7, 7
        
        # Bottleneck
        x4 = self.bottleneck(x4)
        
        # Decoder
        d4 = self.dec4(x4, x3)
        d3 = self.dec3(d4, x2)
        d2 = self.dec2(d3, x1)
        d1 = self.dec1(d2, x0)
        
        out = self.final(d1)
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=True)
        
        return out
