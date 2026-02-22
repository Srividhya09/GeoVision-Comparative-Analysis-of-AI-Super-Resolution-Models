import torch
import torch.nn as nn

# ---------- SRCNN ----------
class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, 5, padding=2)
        self.conv3 = nn.Conv2d(32, 3, 5, padding=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x


# ---------- EDSR ----------
class EDSRBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        residual = x
        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        return x + residual


class EDSR(nn.Module):
    def __init__(self, num_blocks=8):
        super().__init__()
        self.head = nn.Conv2d(3, 64, 3, padding=1)

        self.body = nn.ModuleList([
            EDSRBlock(64) for _ in range(num_blocks)
        ])

        self.tail = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        residual = x
        for block in self.body:
            x = block(x)
        x = x + residual
        x = self.tail(x)
        return x

# ---------- SRGAN ----------
class ResidualBlock(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, num_blocks=5):
        super().__init__()

        self.head = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4),
            nn.PReLU()
        )

        self.body = nn.ModuleList([
            ResidualBlock(64) for _ in range(num_blocks)
        ])

        self.tail = nn.Conv2d(64, 3, 9, padding=4)

    def forward(self, x):
        x = self.head(x)
        residual = x
        for block in self.body:
            x = block(x)
        x = x + residual
        x = self.tail(x)
        return x

# ---------- RCAN ----------
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.conv(self.avg_pool(x))


# =============================
# Residual Channel Attention Block
# =============================
class RCAB(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, 3, padding=1),
            CALayer(channel)
        )

    def forward(self, x):
        return x + self.body(x)


# =============================
# RCAN NETWORK (FINAL)
# =============================
class RCAN(nn.Module):
    def __init__(self, num_blocks=10):
        super().__init__()

        # HEAD
        self.head = nn.Conv2d(3, 64, 3, padding=1)

        # BODY
        self.body = nn.Sequential(
            *[RCAB(64) for _ in range(num_blocks)]
        )

        # TAIL
        self.tail = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        x = x + res
        x = self.tail(x)
        return x
