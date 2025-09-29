from PIL import Image
import numpy as np

from partition import Tree, Data


def log(x):
    return np.log(x + 1e-18)


class SCSSIM:
    def __init__(
        self,
        steps: int = 64,
        decay_rate: float = 5,
        partition_padding: int = 0,
    ):
        self.steps = steps
        self.decay_rate = decay_rate
        self.partition_padding = partition_padding

    def _met(self, c1, c2):
        return np.exp(-self.decay_rate * np.square(np.mean(log(c2) - log(c1)))).item()

    def from_path(self, image1_path: str, image2_path: str):
        with Image.open(image1_path) as image1, Image.open(image2_path) as image2:
            return self.from_pil(image1, image2)

    def from_pil(self, image1: Image.Image, image2: Image.Image):
        return self.from_numpy(np.array(image1), np.array(image2))

    def from_numpy(self, im1: Data, im2: Data):
        tree1 = Tree(im1, self.steps, self.partition_padding)
        tree2 = Tree(im2, self.steps, self.partition_padding)
        c11 = tree1.get_gain_curve(im1)
        c12 = tree1.get_gain_curve(im2)
        c21 = tree2.get_gain_curve(im1)
        c22 = tree2.get_gain_curve(im2)
        return 0.5 * (self._met(c11, c21) + self._met(c12, c22))
