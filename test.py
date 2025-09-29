import os

from metric import SCSSIM

scssim = SCSSIM()

root = "images/examples/"
ref = "kodim16.png"
ref_path = os.path.join(root, ref)

print(f"Reference image: {ref}")

for f in os.listdir(root):
    path = os.path.join(root, f)
    score = scssim.from_path(ref_path, path)
    print(f"{score:.6f}: {f}")
