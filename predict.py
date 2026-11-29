"""Classify asthma versus COPD from 129Xe ventilation MRI with the trained vision transformer.

One scan:      python predict.py --input scan.nii.gz
A folder:      python predict.py --input my_scans/
With maps:     python predict.py --input my_scans/ --maps maps/      (also reports sphericity scores)

The preprocessing matches the test transforms used for the paper.
"""
import argparse
import csv
from pathlib import Path

import monai.transforms as mt
import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import ViT
from monai.visualize import OcclusionSensitivity
from scipy import ndimage

CLASSES = ("COPD", "asthma")                 # order of the network outputs
INPUT_SIZE = (128, 128, 32)
WEIGHTS = Path(__file__).resolve().parent / "model/vit_asthma_copd.pth"

# orientation and padding steps, then intensity scaling and resizing, as used for testing
ORIENT = mt.Compose([
    mt.LoadImaged("image", image_only=True),
    mt.EnsureChannelFirstd("image"),
    mt.Rotate90d("image", k=-1),
    mt.Flipd(keys=["image"], spatial_axis=1),
    mt.DivisiblePadd("image", k=16),
    mt.Lambdad("image", lambda im: im[:1] if im.shape[0] > 1 else im),     # first channel only
])
PREPARE = mt.Compose([
    mt.ScaleIntensityd("image", minv=0, maxv=1),
    mt.Resized("image", spatial_size=INPUT_SIZE, mode="area"),
    mt.ToTensord("image", track_meta=False),
])


class LogitsOnly(torch.nn.Module):
    """MONAI's ViT also returns its hidden states; keep only the class scores."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def build_model():
    return ViT(in_channels=1, img_size=INPUT_SIZE, patch_size=(32, 32, 32), hidden_size=768, mlp_dim=3072,
               num_layers=12, num_heads=12, proj_type="conv", pos_embed_type="none", classification=True,
               num_classes=2, dropout_rate=0.1, spatial_dims=3, post_activation="softmax", qkv_bias=False,
               save_attn=False)


def to_scan_space(volume, oriented_shape, scan_shape):
    """Map a volume from network space back onto the voxel grid of the input scan."""
    resized = torch.nn.functional.interpolate(volume[None, None], size=oriented_shape, mode="trilinear",
                                              align_corners=False)[0, 0].numpy()
    rotated_shape = (scan_shape[1], scan_shape[0], scan_shape[2])             # shape after the 90 degree turn
    crop = tuple(slice((big - small) // 2, (big - small) // 2 + small)        # undo the symmetric padding
                 for big, small in zip(oriented_shape, rotated_shape))
    flipped = np.flip(resized[crop], axis=1)
    return np.ascontiguousarray(np.rot90(flipped, k=1, axes=(0, 1)))


def sphericity_scores(values):
    """Sphericity of the largest region, and mean of the three largest, in an occlusion map (network space).

    Regions are the 10% of voxels with the highest map values after 3 x 3 x 3 closing and opening, using
    face-connected components of at least 5 voxels. Surface area is the number of voxels on a region's boundary.
    """
    mask = values >= np.percentile(values, 90)
    cube = np.ones((3, 3, 3))
    mask = ndimage.binary_opening(ndimage.binary_closing(mask, structure=cube), structure=cube)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    scores = []
    for index in np.argsort(sizes)[::-1][:3]:
        if sizes[index] < 5:
            continue
        region = labels == index + 1
        surface = np.count_nonzero(region & ~ndimage.binary_erosion(region))
        sphericity = (36 * np.pi * float(sizes[index]) ** 2) ** (1 / 3) / surface
        scores.append(float(min(sphericity, 1.0)))
    if not scores:
        return 0.0, 0.0
    return scores[0], float(np.mean(scores))


def find_scans(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"{path} does not exist.")
    scans = sorted(p for p in path.iterdir() if p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith("."))
    if not scans:
        raise SystemExit("No .nii or .nii.gz files found.")
    return scans


def main():
    parser = argparse.ArgumentParser(description="Classify asthma versus COPD from 129Xe ventilation MRI.")
    parser.add_argument("--input", required=True, type=Path, help="a 129Xe ventilation scan, or a folder of scans")
    parser.add_argument("--output", default="predictions.csv", type=Path, help="results spreadsheet")
    parser.add_argument("--maps", type=Path, help="also save occlusion sensitivity maps to this folder (slow on CPU)")
    parser.add_argument("--weights", default=WEIGHTS, type=Path)
    args = parser.parse_args()

    scans = find_scans(args.input)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model = LogitsOnly(model).to(device).eval()
    occlusion = OcclusionSensitivity(model, mask_size=8, n_batch=8, overlap=0.75, verbose=False, activate=False)

    rows, failed = [], []
    for number, scan in enumerate(scans, 1):
        print(f"[{number}/{len(scans)}] {scan.name}")
        try:
            source = nib.load(scan)
            if source.ndim not in (3, 4):
                raise ValueError(f"expected a 3D image, got shape {source.shape}")
            oriented = ORIENT({"image": str(scan)})
            oriented_shape = tuple(oriented["image"].shape[1:])
            x = PREPARE(oriented)["image"][None].to(device).float()
            with torch.no_grad():
                probabilities = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            predicted = int(probabilities.argmax())
            print(f"  {CLASSES[predicted]}  (asthma {probabilities[1]:.1%}, COPD {probabilities[0]:.1%})")
            row = {"file": scan.name, "prediction": CLASSES[predicted],
                   "probability_asthma": round(float(probabilities[1]), 4),
                   "probability_copd": round(float(probabilities[0]), 4)}
            rows.append(row)                      # keep the classification even if the map step fails
            if args.maps:
                print("  computing occlusion sensitivity map ...")
                with torch.no_grad():
                    occ_map, _ = occlusion(x)
                network_map = occ_map[0, predicted].cpu().float()
                largest, top3 = sphericity_scores(network_map.numpy())
                row.update({"sphericity_largest": round(largest, 4), "sphericity_mean_top3": round(top3, 4)})
                print(f"  sphericity: largest region {largest:.3f}, mean of three largest {top3:.3f}")
                values = to_scan_space(network_map, oriented_shape, source.shape[:3])
                args.maps.mkdir(parents=True, exist_ok=True)
                out = args.maps / (scan.name.split(".nii")[0] + "_occlusion.nii.gz")
                nib.save(nib.Nifti1Image(values.astype(np.float32), source.affine), out)
                print(f"  saved {out}")
        except Exception as error:                # report a bad file and carry on with the rest
            print(f"  FAILED: {error}")
            failed.append(scan.name)

    if rows:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} result(s) to {args.output}")
    if failed:
        raise SystemExit(f"{len(failed)} scan(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
