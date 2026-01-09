import torch
import torch.nn as nn
from .blocks import SinusoidalPositionEmbeddings, Block2d

class UNet2dTimeEmb(nn.Module):
    """
    A simplified variant of the Unet architecture.
    """

    def __init__(self, in_channels=1, out_channels=1,
                 down_channels=[32, 32, 32],
                 up_channels=[32, 32, 32],
                 time_emb_dim=32) -> None:
        super().__init__()

        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU()
        )

        # Initial projection
        self.conv0 = nn.Conv2d(in_channels, down_channels[0], 3, padding=1)

        # Downsample
        self.downs = nn.ModuleList([
            Block2d(down_channels[i], down_channels[i + 1], time_emb_dim=0) for i in
            range(len(down_channels) - 1)
        ])

        # Upsample
        self.ups = nn.ModuleList([
            Block2d(up_channels[i], up_channels[i + 1], time_emb_dim, up=True) for i in
            range(len(up_channels) - 1)
        ])

        self.out_conv = nn.Conv2d(up_channels[-1], out_channels, 3, padding=1)

    def forward(self, x, time):
        # Embed time
        t = self.time_mlp(time)
        # Initial conv
        x = self.conv0(x)
        # Unet
        residual_inputs = []
        for down in self.downs:
            x = down(x, t)
            residual_inputs.append(x)

        for up in self.ups:
            residual_x = residual_inputs.pop()
            # Add residual x as additional channels
            x = torch.cat((x, residual_x), dim=1)
            x = up(x, t)
        x = self.out_conv(x)
        return x
