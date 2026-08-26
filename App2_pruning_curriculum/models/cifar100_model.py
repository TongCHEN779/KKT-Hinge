#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch version of the small VGG-style network used in the paper.
"""

import torch
import torch.nn as nn
import ModelLib


ACTIVATIONS = {
    'elu': nn.ELU,
    'relu': nn.ReLU,
    'tanh': nn.Tanh,
}


class Cifar100Net(nn.Module):
    def __init__(self, n_classes=5, activation='elu', dropout_1_rate=0.25,
                 dropout_2_rate=0.5, batch_norm=False, input_size=32):
        super().__init__()
        act = ACTIVATIONS[activation]

        def conv_block(in_ch, out_ch, kernel_size):
            layers = [nn.Conv2d(in_ch, out_ch, kernel_size,
                                padding='same')]
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(act())
            return layers

        features = []
        in_ch = 3
        for out_ch, k in [(32, 3), (64, 3), (128, 3), (256, 2)]:
            features += conv_block(in_ch, out_ch, k)
            features += conv_block(out_ch, out_ch, k)
            features += [nn.MaxPool2d(2), nn.Dropout(dropout_1_rate)]
            in_ch = out_ch
        self.features = nn.Sequential(*features)

        # Size the classifier to the ACTUAL flattened feature dim for this input size
        # (256*2*2=1024 for 32x32 CIFAR; 256*1*1=256 for 28x28 MNIST/FashionMNIST).
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 3, input_size, input_size)).numel()
        classifier = [nn.Flatten(), nn.Linear(flat, 512)]
        if batch_norm:
            classifier.append(nn.BatchNorm1d(512))
        classifier += [act(), nn.Dropout(dropout_2_rate),
                       nn.Linear(512, n_classes)]
        self.classifier = nn.Sequential(*classifier)

    def forward(self, x):
        # returns logits; softmax is applied in the loss / predict helpers
        return self.classifier(self.features(x))


class Cifar100_Model(ModelLib.ModelLib):
    def build_classifier_model(self, dataset, n_classes=5,
                               activation='elu', dropout_1_rate=0.25,
                               dropout_2_rate=0.5,
                               reg_factor=50e-4, bias_reg_factor=None,
                               batch_norm=False):
        n_classes = dataset.n_classes
        # infer spatial size from the dataset's NHWC images (H); default 32 if unavailable
        try:
            input_size = int(dataset.x_train.shape[1])
        except Exception:
            input_size = 32
        model = Cifar100Net(n_classes=n_classes, activation=activation,
                            dropout_1_rate=dropout_1_rate,
                            dropout_2_rate=dropout_2_rate,
                            batch_norm=batch_norm, input_size=input_size)
        # keras l2(reg_factor) adds reg_factor * ||w||^2 to the loss;
        # torch weight_decay adds wd * w to the gradient, so wd = 2 * reg_factor
        model.weight_decay = 2 * reg_factor
        model.bias_weight_decay = 2 * bias_reg_factor if bias_reg_factor else 0.0
        return model
