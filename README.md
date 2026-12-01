# Diabetic Foot Ulcer Detection with YOLOv8

Fine-tuning an Ultralytics YOLOv8 object detector to locate diabetic foot ulcers in foot images.

## What it does

Diabetic foot ulcers are a serious complication of diabetes, and spotting them early matters. This project trains a detector that takes a foot image and draws a bounding box around each ulcer (a single class, `Ulcer`). The work was done with a PhD student from NIT Delhi.

## Approach

- **Label conversion.** The dataset's bounding boxes come as a CSV (`xmin, ymin, xmax, ymax`). The notebook converts them into YOLO text labels (`class x_center y_center width height`).
- **Normalisation.** Box coordinates are normalised to the 0–1 range using the 640x480 image size, as YOLO expects.
- **Split.** The labelled images are split 80/20 into training and validation sets, with a separate test folder.
- **Sanity check.** Boxes are drawn back onto sample images to confirm the labels line up.
- **Fine-tuning.** Training starts from pretrained YOLOv8n (nano) weights at image size 640.
- **Inference.** The best checkpoint (`best.pt`) runs on the test images and saves the predicted boxes.

```
CSV boxes -> YOLO labels -> normalise (0–1) -> train/val split -> fine-tune YOLOv8n -> best.pt -> predict on test images
```

## Results

Training curves and metrics were logged to Weights & Biases: [W&B report](https://wandb.ai/aayudhpanchal-sardar-vallabhbhai-national-institute-of-t/YOLOv8/reports/YOLO-for-Diabetic-Foot-Ulcer-Detection--Vmlldzo5MDY5Mjgy?accessToken=mfxa20xfvkj9nrhc6uhsg55sa91ylp2o7opm5to0ma606a3zv7e3n1fjme3gd7wa).

## Repository structure

| File | Purpose |
|---|---|
| `main.ipynb` | Full workflow: label conversion, normalisation, split, box check, training and test-set prediction |
| `data.yaml` | YOLO dataset config: train/val image paths, one class (`Ulcer`) |

## How to run

The dataset is not publicly available, so it is not included. Any dataset with YOLO-format labels will work.

1. Clone the repository and install Ultralytics:
    ```bash
    git clone https://github.com/AayudhPanchal/Diabetic-Foot-Ulcer-Detection.git
    cd Diabetic-Foot-Ulcer-Detection
    pip install ultralytics opencv-python pandas pillow
    ```
2. Arrange the data and the pretrained weights like this:
    ```
    ├── models/yolov8n.pt
    ├── train/{images,labels}
    ├── val/{images,labels}
    └── test/{images,labels}
    ```
3. Edit the `train` and `val` paths in `data.yaml` so they point to your folders (they are currently absolute Windows paths).
4. Run `main.ipynb`. Set the number of epochs in the training cell first.

## Tech stack

Python, Ultralytics YOLOv8, PyTorch, OpenCV, pandas, Pillow, Weights & Biases.

## Context

Research collaboration with a PhD student from NIT Delhi, July–August 2024.
