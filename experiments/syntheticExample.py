from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def psnr(original, filtered, mask=None):
    error = (original - filtered) ** 2
    if mask is not None:
        error = error[mask]
    mse = np.mean(error)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float('inf')


def main():
    size = 64
    rng = np.random.default_rng(42)

    # Three synthetic training annotations in a common coordinate system.
    masks = np.zeros((3, size, size), dtype=np.float32)
    masks[0, 31, 8:56] = 1
    masks[1, 31, 8:56] = 1
    masks[2, 32, 8:56] = 1
    # Every pixel is valid, so the probability is the mean of the masks.
    probability = masks.mean(axis=0)

    # Separate synthetic test image; its mask is used only for evaluation.
    test_mask = np.zeros((size, size), dtype=bool)
    test_mask[31, 10:54] = True
    original = np.full((size, size), 0.65, dtype=np.float32)
    original[test_mask] = 0.25

    # Add reproducible Gaussian noise, then apply both Gaussian filters.
    noisy = np.clip(original + rng.normal(0, 0.08, original.shape), 0, 1).astype(np.float32)
    weak = cv2.GaussianBlur(noisy, (3, 3), 0.6)
    strong = cv2.GaussianBlur(noisy, (7, 7), 1.8)
    adaptive = probability * weak + (1 - probability) * strong

    output = Path(__file__).resolve().parent.parent / 'results' / 'synthetic_example'
    # Running a downloaded copy outside experiments/ writes beside the script.
    if Path(__file__).resolve().parent.name != 'experiments':
        output = Path(__file__).resolve().parent / 'results' / 'synthetic_example'
    output.mkdir(parents=True, exist_ok=True)

    panels = [
        (masks[0], 'Training mask 1'), (masks[1], 'Training mask 2'),
        (masks[2], 'Training mask 3'), (probability, 'Probability map'),
        (original, 'Original test image'), (noisy, 'Noisy image'),
        (weak, 'Weak Gaussian'), (strong, 'Strong Gaussian'),
        (adaptive, 'Adaptive Direct'),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), constrained_layout=True)
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img, cmap='viridis' if title == 'Probability map' else 'gray',
                  vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(title, fontsize=11)
        ax.axis('off')
    fig.savefig(output / 'synthetic_example.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    print('Method                 Global PSNR   Vessel PSNR')
    for label, img in [('Noisy', noisy), ('Weak Gaussian', weak),
                       ('Strong Gaussian', strong), ('Adaptive Direct', adaptive)]:
        print(f'{label:22s} {psnr(original, img):11.3f} {psnr(original, img, test_mask):13.3f}')
    print(f'P(20, 31) = {probability[31, 20]:.3f}')
    print(f'P(20, 32) = {probability[32, 20]:.3f}')
    print(f'P(20, 20) = {probability[20, 20]:.3f}')
    print(f'At (20, 31): weak={weak[31,20]:.3f}, strong={strong[31,20]:.3f}, adaptive={adaptive[31,20]:.3f}')
    print(f'Figure saved to {output / "synthetic_example.png"}')


if __name__ == '__main__':
    main()
