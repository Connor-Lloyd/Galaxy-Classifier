# Galaxy-Classifier
# Classifying Galaxy Shapes with Deep Learning

A class project for [Course Name] by [Your Name].

This project fine-tunes a **ResNet50** (pretrained on ImageNet) to classify galaxy images into 10 shape categories, such as spiral, merging, and edge-on, using PyTorch in a Jupyter notebook.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **83%** (1,774 unseen images) |
| Best validation accuracy | 84.0% |
| Final training accuracy | 86.1% |

Training and validation accuracy stayed within about 2 points of each other, so overfitting was minimal.

- **Easiest classes:** edge-on with bulge, round smooth, merging, and edge-on no bulge (F1 of about 0.90 or higher)
- **Hardest classes:** disturbed (F1 0.53) and cigar shaped (F1 0.64). Cigar shaped is also the rarest class, with only 28 test images.

The full per-class report, training curves, confusion matrix, and examples of misclassified galaxies are in `notebook.ipynb`.

## Dataset

[Galaxy10 DECaLS](https://huggingface.co/datasets/matthieulel/galaxy10_decals): about 17,700 color galaxy images (256x256) in 10 classes. The images come from the DESI Legacy Imaging Surveys, and the labels come from Galaxy Zoo. This project loads the Hugging Face copy uploaded by `matthieulel`.

## Approach

1. Load the dataset and look at the class distribution and example images.
2. Resize to 224x224 and normalize with ImageNet statistics. The training images get random flips and rotations, which are safe because galaxies have no "up".
3. Replace ResNet50's final layer with a new 10-class layer and fine-tune all layers for 5 epochs (AdamW, learning rate 1e-4).
4. Evaluate on the held-out test set with a classification report, a confusion matrix, and a look at the model's mistakes.
5. Compare against the original ImageNet ResNet50 to show what it predicts for a galaxy before fine-tuning.

## Files

| File | Purpose |
|---|---|
| `notebook.ipynb` | Full project: data, training, evaluation, and conclusions |
| `demo.ipynb` | Lightweight notebook that loads saved weights for live testing (no training) |
| `requirements.txt` | Python dependencies |

The trained weights (`galaxy_resnet50.pth`, about 100 MB) are not stored in this repo. Running `notebook.ipynb` creates them.

## Setup

```bash
git clone <this repo's URL>
cd <repo folder>
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then open the notebook in VS Code or Jupyter and select the `.venv` environment as the kernel.

**GPU note:** if you have an NVIDIA GPU, install PyTorch with CUDA support using the command from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`. Otherwise `pip` may install the CPU-only version. On a CPU, set `SUBSET = 3000` in the settings cell of `notebook.ipynb` to train on fewer images.

## How to run

- **Train and evaluate:** run `notebook.ipynb` from top to bottom. The first run downloads about 2.5 GB of data, which is cached afterward. After training, save the weights with `torch.save(model.state_dict(), "galaxy_resnet50.pth")`.
- **Live demo:** put `galaxy_resnet50.pth` next to `demo.ipynb` and run it. It only downloads the test images.

## Credits and acknowledgments

- Dataset: Galaxy10 DECaLS (DESI Legacy Imaging Surveys images, Galaxy Zoo labels), via the Hugging Face dataset by `matthieulel`
- Libraries: PyTorch, torchvision, Hugging Face Datasets, scikit-learn, matplotlib
- Pretrained model: ResNet50 ImageNet weights from torchvision
- I used an AI assistant (Claude) to help draft the initial notebook structure and to help with debugging and setup.