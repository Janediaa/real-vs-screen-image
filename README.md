# Screen Recapture Detection

Classifies an image as a **real photo** or a **photo of a screen** (recapture).

Output is a float between 0 and 1:
- `0` = real photo
- `1` = screen photo

## Install

```bash
pip install -r requirements.txt
```

## Prepare Dataset

Place images in the dataset folders:

```
dataset/
    real/       # ~41 real photos
    screen/     # ~41 screen photos
```

## Train

```bash
python classifier.py
```

This extracts features and trains a classifier. The model is saved to `model/classifier.joblib`.

## Predict

```bash
python predict.py some_image.jpg
```

Outputs a single float, e.g. `0.91`.

## Project Structure

```
predict.py          CLI entry point
classifier.py       Feature extraction, training, prediction
utils.py            Image loading and validation helpers
requirements.txt    Python dependencies
dataset/
    real/           Real photos
    screen/         Screen photos
model/              Trained model output
```

## Features Used

- FFT frequency distribution
- Laplacian sharpness
- Local Binary Patterns (texture)
- BGR and HSV color statistics
- Canny edge density
- Sobel gradient magnitude
