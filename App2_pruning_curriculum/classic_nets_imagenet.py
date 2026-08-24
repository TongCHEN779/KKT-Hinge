# Extract "transfer values" (penultimate-layer features) from
# classic ImageNet-pretrained networks, using torchvision.

import numpy as np
import PIL.Image
import torch
import torchvision.models as tvm


def _build_feature_extractor(input_model):
    """Return (model, transforms, feature_dim) with the classifier head removed."""
    if input_model == "vgg16":
        weights = tvm.VGG16_Weights.IMAGENET1K_V1
        model = tvm.vgg16(weights=weights)
        model.classifier = model.classifier[:-1]  # 4096-dim fc2 features
        dim = 4096
    elif input_model == "vgg19":
        weights = tvm.VGG19_Weights.IMAGENET1K_V1
        model = tvm.vgg19(weights=weights)
        model.classifier = model.classifier[:-1]
        dim = 4096
    elif input_model == "resnet":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V1
        model = tvm.resnet50(weights=weights)
        model.fc = torch.nn.Identity()  # 2048-dim pooled features
        dim = 2048
    elif input_model == "inception":
        weights = tvm.Inception_V3_Weights.IMAGENET1K_V1
        model = tvm.inception_v3(weights=weights)
        model.fc = torch.nn.Identity()
        model.aux_logits = False
        model.AuxLogits = None
        dim = 2048
    else:
        # note: xception is not available in torchvision
        print("unsupported imagenet network")
        raise ValueError
    return model, weights.transforms(), dim


def classify_img(input_images, input_model, batch_size=32):
    """
    :param input_images: 4-dim numpy array (N, H, W, 3), pixels in [0, 255].
    :param input_model: one of "vgg16", "vgg19", "inception", "resnet".
    :return: 2-dim numpy array (N, feature_dim) of transfer values.
    """
    num_images = input_images.shape[0]

    print("[INFO] loading {}...".format(input_model))
    model, transform, dim = _build_feature_extractor(input_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    transfer_values = np.zeros((num_images, dim), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, num_images, batch_size):
            stop = min(start + batch_size, num_images)
            batch = torch.stack([
                transform(PIL.Image.fromarray(
                    np.uint8(input_images[i])).convert("RGB"))
                for i in range(start, stop)])
            out = model(batch.to(device))
            transfer_values[start:stop] = out.cpu().numpy()
            print("transferring image: " + str(stop) + r"/" + str(num_images),
                  end='\r')
    print("transferring image: " + str(num_images) + r"/" + str(num_images))
    return transfer_values
