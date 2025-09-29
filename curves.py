import os
import json
from tqdm import tqdm

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import skimage

from metric import SCSSIM, Data

scssim = SCSSIM()


def center_crop(image: Image.Image, w, h):
    width, height = image.size
    left = (width - w) // 2
    top = (height - h) // 2
    right = left + w
    bottom = top + h
    return image.crop((left, top, right, bottom))


def add_gaussian_noise(image: Data, var: float) -> Data:
    return (
        skimage.util.random_noise(image, mode="gaussian", var=var, rng=4) * 255
    ).astype(np.uint8)


def add_salt_and_pepper_noise(image: Data, amount: float) -> Data:
    return (
        skimage.util.random_noise(image, mode="s&p", amount=amount) * 255  # , rng=4
    ).astype(np.uint8)


def add_gaussian_blur(image: Data, sigma: float) -> Data:
    return (skimage.filters.gaussian(image, sigma, channel_axis=2) * 255).astype(
        np.uint8
    )


def test(type):
    dir = "images/kodak/"
    files = os.listdir(dir)
    if type == "snp":
        xs = np.arange(0.05, 0.91, 0.05).tolist()  # s&p noise
    elif type == "gn":
        xs = np.arange(0.05, 0.91, 0.05).tolist()  # gaussian noise
    elif type == "gb":
        xs = np.arange(1.0, 20.1, 1.0).tolist()  # gaussian blur
    elif type == "rot":
        xs = np.arange(3, 91, 6).tolist()  # rotation
    elif type == "zm":
        xs = np.arange(1.05, 2.01, 0.05).tolist()  # zoom in
    elif type == "sft":
        xs = np.arange(5, 101, 5).tolist()  # shift
    else:
        assert False
    scssimss = []
    for f in tqdm(files):
        scssims = []
        with Image.open(dir + f) as oim1:
            if type == "snp" or type == "gn" or type == "gb" or type == "zm":
                im1 = np.array(oim1)
            elif type == "rot":
                im1 = np.array(center_crop(oim1, 362, 362))
            elif type == "sft":
                im1 = np.array(center_crop(oim1, 512, 512))
            else:
                assert False
        for x in tqdm(xs):
            if type == "snp":
                im2 = add_salt_and_pepper_noise(im1, x)
            elif type == "gn":
                im2 = add_gaussian_noise(im1, x)
            elif type == "gb":
                im2 = add_gaussian_blur(im1, x)
            elif type == "rot":
                oim2 = oim1.rotate(x, resample=Image.Resampling.BICUBIC)
                im2 = np.array(center_crop(oim2, 362, 362))
            elif type == "zm":
                w, h = int(np.round(768 / x)), int(np.round(512 / x))
                oim2 = center_crop(oim1, w, h).resize((768, 512))
                im2 = np.array(oim2)
            elif type == "sft":
                oim2 = oim1.crop((128 + x, 0, 640 + x, 512))
                im2 = np.array(oim2)
            else:
                assert False
            score = scssim.from_numpy(im1, im2)
            scssims.append(score)
        scssimss.append(scssims)

    os.makedirs("results", exist_ok=True)
    with open(f"results/{type}.json", "w") as f:
        json.dump({"xs": xs, "scssimss": scssimss}, f)


fig, ax = plt.subplots(2, 3)


def plot(type):
    with open(f"results/{type}.json") as f:
        data = json.load(f)
    if type == "snp":
        i, j = 0, 0
        xlabel = "salt & pepper noise"
        title = "(a)"
    elif type == "gn":
        i, j = 0, 1
        title = "(b)"
        xlabel = "gaussian noise"
    elif type == "gb":
        i, j = 0, 2
        title = "(c)"
        xlabel = "gaussian blur"
    elif type == "rot":
        i, j = 1, 0
        title = "(d)"
        xlabel = "rotation"
    elif type == "zm":
        i, j = 1, 1
        title = "(e)"
        xlabel = "zoom in"
    elif type == "sft":
        xlabel = "translation"
        title = "(f)"
        i, j = 1, 2
    else:
        assert False
    ax[i, j].grid(True)
    ax[i, j].set_ylim(0, 1.05)
    ax[i, j].set_yticks(np.arange(0, 1.01, 0.25))
    ax[i, j].set_title(title)
    ax[i, j].set_xlabel(xlabel)
    ax[i, j].plot(data["xs"], np.mean(data["scssimss"], axis=0), f"r.-", label="SCSSIM")


test("snp")
test("gn")
test("gb")
test("rot")
test("zm")
test("sft")

plot("snp")
plot("gn")
plot("gb")
plot("rot")
plot("zm")
plot("sft")

fig.set_figwidth(8)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("results/grid.png", dpi=300)
