# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    U-Net basic block:
        Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """
    Downsampling block:
        MaxPool2d -> DoubleConv
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.down = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.down(x)


class Up(nn.Module):
    """
    Upsampling block:
        Upsample / ConvTranspose2d -> concatenate skip feature -> DoubleConv
    """

    def __init__(self, in_channels, skip_channels, out_channels, bilinear=True):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(
                scale_factor=2,
                mode="bilinear",
                align_corners=True,
            )
            self.conv = DoubleConv(in_channels + skip_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels,
                in_channels // 2,
                kernel_size=2,
                stride=2,
            )
            self.conv = DoubleConv(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # In case input size is not perfectly divisible by 16,
        # resize x to match the skip connection feature size.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=True,
            )

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """
    Final 1x1 convolution to produce per-pixel class logits.
    """

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            num_classes,
            kernel_size=1,
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net for semantic segmentation.

    Input:
        x: [B, 3, H, W]

    Output:
        logits: [B, num_classes, H, W]
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=8,
        base_channels=64,
        bilinear=True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.bilinear = bilinear

        # Encoder
        self.inc = DoubleConv(in_channels, base_channels)              # 64
        self.down1 = Down(base_channels, base_channels * 2)            # 128
        self.down2 = Down(base_channels * 2, base_channels * 4)        # 256
        self.down3 = Down(base_channels * 4, base_channels * 8)        # 512
        self.down4 = Down(base_channels * 8, base_channels * 16)       # 1024

        # Decoder
        self.up1 = Up(
            in_channels=base_channels * 16,
            skip_channels=base_channels * 8,
            out_channels=base_channels * 8,
            bilinear=bilinear,
        )
        self.up2 = Up(
            in_channels=base_channels * 8,
            skip_channels=base_channels * 4,
            out_channels=base_channels * 4,
            bilinear=bilinear,
        )
        self.up3 = Up(
            in_channels=base_channels * 4,
            skip_channels=base_channels * 2,
            out_channels=base_channels * 2,
            bilinear=bilinear,
        )
        self.up4 = Up(
            in_channels=base_channels * 2,
            skip_channels=base_channels,
            out_channels=base_channels,
            bilinear=bilinear,
        )

        self.outc = OutConv(base_channels, num_classes)

        self._initialize_weights()

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)       # [B, 64, H, W]
        x2 = self.down1(x1)    # [B, 128, H/2, W/2]
        x3 = self.down2(x2)    # [B, 256, H/4, W/4]
        x4 = self.down3(x3)    # [B, 512, H/8, W/8]
        x5 = self.down4(x4)    # [B, 1024, H/16, W/16]

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits

    def _initialize_weights(self):
 

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)


if __name__ == "__main__":
    model = UNet(
        in_channels=3,
        num_classes=8,
        base_channels=64,
        bilinear=True,
    )

    x = torch.randn(2, 3, 256, 256)
    y = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", y.shape)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Total params:", total_params)
    print("Trainable params:", trainable_params)