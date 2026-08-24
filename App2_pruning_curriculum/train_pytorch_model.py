#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch replacement for the original train_keras_model.py.
Keeps the same batch-level training interface used by the
curriculum-learning pipeline.
"""
import numpy as np
import time
import torch
import torch.nn as nn


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compile_model(model, initial_lr=1e-3, loss='categorical_crossentropy',
                  optimizer='adam', metrics=None, momentum=0.0):
    """
    Attach an optimizer and loss criterion to the model
    (moral equivalent of keras' model.compile).
    """
    device = get_device()
    model.to(device)
    model.device = device

    # per-layer L2 regularization is implemented via weight decay;
    # the factors are set by the model builder (see models/cifar100_model.py)
    weight_decay = getattr(model, "weight_decay", 0.0)
    bias_weight_decay = getattr(model, "bias_weight_decay", 0.0)
    decay_params, bias_params = [], []
    for name, p in model.named_parameters():
        (bias_params if name.endswith("bias") else decay_params).append(p)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": bias_params, "weight_decay": bias_weight_decay},
    ]

    if optimizer == 'adam':
        model.optimizer = torch.optim.Adam(param_groups, lr=initial_lr,
                                           betas=(0.9, 0.999))
    elif optimizer == 'sgd':
        model.optimizer = torch.optim.SGD(param_groups, lr=initial_lr,
                                          momentum=momentum)
    else:
        print("optimizer not supported")
        raise ValueError

    if loss == 'categorical_crossentropy':
        model.criterion = nn.CrossEntropyLoss()
    else:
        print("loss not supported")
        raise ValueError


def set_lr(model, lr):
    for group in model.optimizer.param_groups:
        group['lr'] = lr


def _to_tensors(model, x, y=None):
    """numpy NHWC images (+ one-hot labels) -> torch NCHW tensors on device."""
    x_t = torch.from_numpy(np.ascontiguousarray(
        x.transpose(0, 3, 1, 2))).float().to(model.device)
    if y is None:
        return x_t
    y_t = torch.from_numpy(np.argmax(y, axis=1)).long().to(model.device)
    return x_t, y_t


def train_on_batch(model, batch_x, batch_y):
    model.train()
    x, y = _to_tensors(model, batch_x, batch_y)
    model.optimizer.zero_grad()
    logits = model(x)
    loss = model.criterion(logits, y)
    loss.backward()
    model.optimizer.step()
    acc = (logits.argmax(dim=1) == y).float().mean().item()
    return loss.item(), acc


def evaluate_model(model, x, y, batch_size=500):
    model.eval()
    total_loss, correct, n = 0.0, 0, x.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            xb, yb = _to_tensors(model, x[start:stop], y[start:stop])
            logits = model(xb)
            total_loss += model.criterion(logits, yb).item() * (stop - start)
            correct += (logits.argmax(dim=1) == yb).sum().item()
    return total_loss / n, correct / n


def predict_model(model, x, batch_size=500):
    """Return softmax probabilities as a numpy array."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            stop = min(start + batch_size, x.shape[0])
            xb = _to_tensors(model, x[start:stop])
            outputs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def basic_data_function(x_train, y_train, batch, history, model):
    return x_train, y_train


def basic_lr_scheduler(initial_lr, batch, history):
    return initial_lr


def generate_random_batch(x, y, batch_size):
    size_data = x.shape[0]
    cur_batch_idxs = np.random.choice(size_data, batch_size, replace=False)
    return x[cur_batch_idxs, :, :, :], y[cur_batch_idxs, :]


def train_model_batches(model, dataset, num_batches, batch_size=100,
                        test_each=50, batch_generator=generate_random_batch, initial_lr=1e-3,
                        lr_scheduler=basic_lr_scheduler, loss='categorical_crossentropy',
                        data_function=basic_data_function,
                        verbose=False):

    x_train = dataset.x_train
    y_train = dataset.y_train_labels
    x_test = dataset.x_test
    y_test = dataset.y_test_labels

    history = {"loss": [], "acc": [], "val_loss": [], "val_acc": [], "batch_num": [], "data_size": []}
    start_time = time.time()
    for batch in range(num_batches):
        cur_x, cur_y = data_function(x_train, y_train, batch, history, model)
        cur_lr = lr_scheduler(initial_lr, batch, history)
        set_lr(model, cur_lr)
        batch_x, batch_y = batch_generator(cur_x, cur_y, batch_size)
        cur_loss, cur_accuracy = train_on_batch(model, batch_x, batch_y)
        history["loss"].append(cur_loss)
        history["acc"].append(cur_accuracy)
        history["data_size"].append(cur_x.shape[0])
        if test_each is not None and (batch+1) % test_each == 0:
            cur_val_loss, cur_val_acc = evaluate_model(model, x_test, y_test)
            history["val_loss"].append(cur_val_loss)
            history["val_acc"].append(cur_val_acc)
            history["batch_num"].append(batch)
            if verbose:
                print("val accuracy:", cur_val_acc)
        if verbose and (batch+1) % 5 == 0:
            print("batch: " + str(batch+1) + r"/" + str(num_batches))
            print("last lr used: " + str(cur_lr))
            print("data_size: " + str(cur_x.shape[0]))
            print("loss: " + str(cur_loss))
            print("--- %s seconds ---" % (time.time() - start_time))
            start_time = time.time()

    return history
