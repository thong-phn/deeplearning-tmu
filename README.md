# Polyp Segmentation with U-Net Variants

This project compares six U-Net variants that segment polyps in colonoscopy images. It tests how well each network works in two settings:

- **Single-center:** train and test on [Kvasir-SEG](https://www.kaggle.com/datasets/debeshjha1/kvasirseg) (800 training, 100 validation, and 100 test images).
- **Multi-center:** train and validate on centers C1 to C5 of [PolypGen](https://www.kaggle.com/datasets/thongp/polypgen-ee8223), and test on the unseen center C6. The validation center rotates, which gives five folds.

## Results

| Network | Name in code | Parameters | Dice, Kvasir-SEG | Dice, PolypGen C6 |
|---|---|---:|---:|---:|
| Depthwise U-Net (1 conv) | `depthwiseunet_1conv` | 457,793 | 0.7113 | 0.5222 ± 0.0369 |
| Depthwise U-Net (2 conv) | `depthwiseunet` | 919,585 | 0.7439 | **0.6022 ± 0.0162** |
| U-Net (1 conv) | `unet` | 3,922,113 | 0.7097 | 0.5431 ± 0.0262 |
| Attention U-Net | `attention_unet` | 4,053,397 | 0.7472 | 0.5442 ± 0.0101 |
| U-Net (2 conv) | `doubleunet` | 7,852,545 | 0.7351 | 0.4849 ± 0.1097 |
| ResUNet | `resunet` | 8,292,257 | **0.8022** | 0.5592 ± 0.0388 |

The Kvasir-SEG values come from one run. The PolypGen values are the mean and standard deviation over five folds. "1 conv" and "2 conv" give the number of convolutions per block. `doubleunet` is not the published DoubleU-Net.

- All Dice scores are lower on the unseen center.
- The ResUNet is best on Kvasir-SEG. The Depthwise U-Net (2 conv) is best on the unseen center, with about 9 times fewer parameters.
- These results suggest that more parameters do not improve generalization to an unseen center.
- In the PolypGen failure analysis (fold C1), a prediction in the wrong location is the most common failure. The networks fail mostly on the same images.

**Limitations:** Only C6 is a test center. Five folds are not enough to rank the middle networks.

## Notebooks

| Notebook | Purpose |
|---|---|
| `single-center.ipynb` | Train and test on Kvasir-SEG |
| `multi-center.ipynb` | Train and test on PolypGen |
| `single-failure-analysis.ipynb` | Analyze failures on the Kvasir-SEG test set |
| `multi-failure-analysis.ipynb` | Analyze failures on PolypGen C6 (fold C1) |
| `export.ipynb` | Convert the fold C1 models to TFLite (float32) and compare them with Keras |
| `edgeimpulse_profile.ipynb` | Estimate memory use and inference time on Raspberry Pi with Edge Impulse |

## How to run

1. Install the packages: `pip install tensorflow numpy pandas matplotlib kagglehub jupyter`. The Edge Impulse notebook also needs `edgeimpulse` and an API key.
2. Run a training notebook. It downloads its dataset with `kagglehub`. We trained on Kaggle with two NVIDIA T4 GPUs.
3. In `multi-center.ipynb`, uncomment the entries in `MODELS` to train all six networks.
4. Move the trained models from `models/` to `models/single/` or `models/multi/`. The other notebooks read them from there.
5. For the failure analysis and the export, put the datasets in `datasets/Kvasir-SEG` and `datasets/PolypGen2021_MultiCenterData_v3`.

The datasets and the trained models are not in this repository.
