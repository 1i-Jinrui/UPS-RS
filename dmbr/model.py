
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAdjuster(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConvBranchBase(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        use_dropout: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding="same",
            dilation=dilation,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(0.4) if use_dropout else nn.Identity()


class LinearBranch(ConvBranchBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.bn(self.conv(x)))


class NonLinearBranch(ConvBranchBase):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(F.relu(self.bn(self.conv(x))))


class MultiBranchConvModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_dropout: bool = True,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        branch_channels = out_channels // 8
        kernel_sizes = (3, 5, 9, 15)
        self.linear_branches = nn.ModuleList(
            [
                LinearBranch(
                    in_channels,
                    branch_channels,
                    kernel_size,
                    dilation,
                    use_dropout,
                )
                for kernel_size in kernel_sizes
            ]
        )
        self.nonlinear_branches = nn.ModuleList(
            [
                NonLinearBranch(
                    in_channels,
                    branch_channels,
                    kernel_size,
                    dilation,
                    use_dropout,
                )
                for kernel_size in kernel_sizes
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        linear = [branch(x) for branch in self.linear_branches]
        nonlinear = [branch(x) for branch in self.nonlinear_branches]
        return torch.cat(linear + nonlinear, dim=1)


class ConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, use_dropout: bool = True
    ) -> None:
        super().__init__()
        self.conv_module = MultiBranchConvModule(
            in_channels, out_channels, use_dropout, dilation=1
        )
        self.dilated_conv_module = MultiBranchConvModule(
            out_channels, out_channels, use_dropout, dilation=3
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dilated_conv_module(self.conv_module(x))


class ResidualConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, use_dropout: bool = True
    ) -> None:
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels, use_dropout)
        self.channel_adjuster = ChannelAdjuster(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_block(x) + self.channel_adjuster(x)


class DeepMultiBranchResNet(nn.Module):
    """Deep multi-branch residual network used as the first UPS-RS stage."""

    def __init__(self, use_dropout: bool = True) -> None:
        super().__init__()
        self.initial_block = ConvBlock(1, 128, use_dropout)
        self.residual_block1 = ResidualConvBlock(128, 64, use_dropout)
        self.residual_block2 = ResidualConvBlock(64, 32, use_dropout)
        self.residual_block3 = ResidualConvBlock(32, 16, use_dropout)
        self.final_conv = nn.Conv1d(16, 1, kernel_size=9, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial_block(x)
        x = self.residual_block1(x)
        x = self.residual_block2(x)
        x = self.residual_block3(x)
        return self.final_conv(x)
