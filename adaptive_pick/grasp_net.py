"""Learned grasp planning with GR-ConvNet.

GR-ConvNet (Kumra, Joshi, Sahin: "Antipodal Robotic Grasping using Generative Residual Convolutional
Neural Network", IROS 2020) predicts, for every pixel of a 224x224 depth image, the quality of a
top-down parallel-jaw grasp centred there, the gripper angle and the opening width.

The network definition below follows the authors' code (github.com/skumra/robotic-grasping,
BSD-3-Clause). The weights are theirs, trained on the Jacquard dataset with depth input only;
they are not retrained for this project.

This module does not import MuJoCo, so PyTorch can be loaded before the simulator's renderer.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 224                  # network input size (pixels)
WIDTH_SCALE = 150.0         # the width output is a fraction of 150 pixels


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x_in):
        x = F.relu(self.bn1(self.conv1(x_in)))
        return self.bn2(self.conv2(x)) + x_in


class GRConvNet(nn.Module):
    """3 down-sampling convolutions, 5 residual blocks, 3 up-sampling convolutions, 4 output maps."""

    def __init__(self, input_channels=1, ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, ch, 9, padding=4)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch * 2, 4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(ch * 2)
        self.conv3 = nn.Conv2d(ch * 2, ch * 4, 4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(ch * 4)
        for k in range(1, 6):
            setattr(self, f"res{k}", ResidualBlock(ch * 4))
        self.conv4 = nn.ConvTranspose2d(ch * 4, ch * 2, 4, stride=2, padding=1, output_padding=1)
        self.bn4 = nn.BatchNorm2d(ch * 2)
        self.conv5 = nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=2, output_padding=1)
        self.bn5 = nn.BatchNorm2d(ch)
        self.conv6 = nn.ConvTranspose2d(ch, ch, 9, padding=4)
        self.pos_output = nn.Conv2d(ch, 1, 2)
        self.cos_output = nn.Conv2d(ch, 1, 2)
        self.sin_output = nn.Conv2d(ch, 1, 2)
        self.width_output = nn.Conv2d(ch, 1, 2)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        for k in range(1, 6):
            x = getattr(self, f"res{k}")(x)
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.conv6(x)
        return self.pos_output(x), self.cos_output(x), self.sin_output(x), self.width_output(x)


class GraspNet:
    """Wraps the network: depth crop in, quality / angle / width maps out."""

    def __init__(self, weights):
        self.net = GRConvNet()
        self.net.load_state_dict(torch.load(weights, map_location="cpu"))
        self.net.eval()
        self.predict(np.zeros((SIZE, SIZE), np.float32))       # warm-up

    @torch.no_grad()
    def predict(self, depth):
        """depth: SIZE x SIZE metres. Returns quality (0-1), angle (rad) and width (pixels) maps."""
        x = np.clip(depth - depth.mean(), -1, 1).astype(np.float32)    # same normalisation as in training
        q, c, s, w = self.net(torch.from_numpy(x)[None, None])
        q = cv2.GaussianBlur(q.squeeze().numpy(), (0, 0), 2.0)
        ang = cv2.GaussianBlur((torch.atan2(s, c) / 2).squeeze().numpy(), (0, 0), 2.0)
        width = cv2.GaussianBlur(w.squeeze().numpy() * WIDTH_SCALE, (0, 0), 1.0)
        return q, ang, width
