########################################################################
#
# The Inception Model v3 for PyTorch.
#
# Pre-trained ImageNet network used to compute "transfer values"
# (the activations of the last layer before the classifier) for
# arbitrary images. Weights are downloaded automatically by
# torchvision on first use.
#
# This module keeps the same public API as the original
# TensorFlow-based implementation (from the Hvass-Labs tutorials):
#   maybe_download(), Inception, transfer_values_cache()
#
########################################################################

import numpy as np
import PIL.Image
import torch
import torchvision

from cache import cache

########################################################################

# Directory kept for backwards compatibility with the old API.
# torchvision manages its own weight cache (~/.cache/torch).
data_dir = "data/inception/"


def maybe_download():
    """
    Weights are downloaded automatically by torchvision when the
    Inception model is first instantiated. Kept for API compatibility.
    """
    pass


########################################################################


class Inception:
    """
    Inception-v3 model pre-trained on ImageNet.
    Used to compute transfer values (2048-dim features from the layer
    before the final classifier).
    """

    # input size expected by inception v3
    input_size = 299

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = torchvision.models.Inception_V3_Weights.IMAGENET1K_V1
        model = torchvision.models.inception_v3(weights=weights)
        model.fc = torch.nn.Identity()  # output of global avg-pool: 2048-dim
        model.aux_logits = False
        model.AuxLogits = None
        model.eval()
        self.model = model.to(self.device)
        self.transform = weights.transforms()

    def close(self):
        pass

    def _prepare(self, image=None, image_path=None):
        if image is None:
            img = PIL.Image.open(image_path).convert("RGB")
        else:
            img = PIL.Image.fromarray(np.uint8(image)).convert("RGB")
        return self.transform(img)

    def transfer_values(self, image_path=None, image=None):
        """
        Calculate the transfer values for a single image.

        :param image_path: path to an image file.
        :param image: 3-dim numpy array (H, W, 3), pixels in [0, 255].
        :return: 1-dim numpy array of length 2048.
        """
        x = self._prepare(image=image, image_path=image_path)
        with torch.no_grad():
            out = self.model(x.unsqueeze(0).to(self.device))
        return out.squeeze(0).cpu().numpy()

    def transfer_values_batch(self, images, batch_size=64):
        """
        Calculate transfer values for a batch of images.

        :param images: 4-dim numpy array (N, H, W, 3), pixels in [0, 255].
        :return: 2-dim numpy array (N, 2048).
        """
        n = len(images)
        result = np.zeros((n, 2048), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                batch = torch.stack([self._prepare(image=images[i])
                                     for i in range(start, stop)])
                out = self.model(batch.to(self.device))
                result[start:stop] = out.cpu().numpy()
                print("- Processing image: {0:>6} / {1}".format(stop, n),
                      end='\r')
        print()
        return result


########################################################################


def process_images(fn, images=None, image_paths=None):
    """
    Call the function fn() for each image. Kept for API compatibility.
    """
    using_images = images is not None
    num_images = len(images) if using_images else len(image_paths)
    result = []
    for i in range(num_images):
        print("- Processing image: {0:>6} / {1}".format(i + 1, num_images),
              end='\r')
        if using_images:
            result.append(fn(image=images[i]))
        else:
            result.append(fn(image_path=image_paths[i]))
    print()
    return np.array(result)


def transfer_values_cache(cache_path, model, images=None, image_paths=None):
    """
    If the cache-file exists, reload the transfer values; otherwise
    compute them with the given model and save them to the cache-file.

    :param cache_path: file to save/load the cached transfer values.
    :param model: instance of the Inception class.
    :param images: 4-dim numpy array (N, H, W, 3), pixels in [0, 255].
    :param image_paths: list of image file paths (alternative to images).
    :return: transfer values, shape (N, 2048).
    """
    if images is not None:
        fn = lambda: model.transfer_values_batch(images)
    else:
        fn = lambda: process_images(fn=model.transfer_values,
                                    image_paths=image_paths)
    return cache(cache_path=cache_path, fn=fn)

########################################################################
