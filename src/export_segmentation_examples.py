import os
import numpy as np
import matplotlib.pyplot as plt

def save_img(arr, out_path):
    # arr shape: (256,256,1)
    img = arr.squeeze()
    plt.figure()
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()

def save_overlay(img, mask, out_path):
    img = img.squeeze()
    mask = mask.squeeze()

    plt.figure()
    plt.imshow(img, cmap="gray")
    plt.imshow(mask, alpha=0.4)   # overlay
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()

def main():
    os.makedirs("results/segmentation_png", exist_ok=True)

    for i in range(5):
        img = np.load(f"results/sample_{i}_img.npy")
        pred = np.load(f"results/sample_{i}_predmask.npy")
        true = np.load(f"results/sample_{i}_trmask.npy")

        save_img(img, f"results/segmentation_png/{i}_image.png")
        save_img(true, f"results/segmentation_png/{i}_true_mask.png")
        save_img(pred, f"results/segmentation_png/{i}_pred_mask.png")

        save_overlay(img, true, f"results/segmentation_png/{i}_overlay_true.png")
        save_overlay(img, pred, f"results/segmentation_png/{i}_overlay_pred.png")

    print("Saved PNG images to: results/segmentation_png/")

if __name__ == "__main__":
    main()
