# Waste Sorting with Transfer Learning

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-F7931E?logo=scikit-learn&logoColor=white)

Image classification of household waste into 12 classes with a pretrained CNN (EfficientNetB0 by default; MobileNetV2 and ResNet50 are selectable in the config cell). The model is trained in two phases: a new classification head on a frozen backbone, then fine-tuning of the last backbone layers at a low learning rate. Class weights are used to counter class imbalance.

> **Status:** the saved notebook has **no recorded outputs** (no training logs, metrics or plots). This repo therefore reports no results. Run the notebook to produce them.

## Highlights

- **Two-phase transfer learning:** 8 head-training epochs with the backbone frozen (Adam, lr 1e-3), then up to 10 fine-tuning epochs with the last 30 backbone layers unfrozen (Adam, lr 1e-5). These are the configured maximums; early stopping on validation loss (patience 3) can end each phase sooner.
- **Backbone-matched preprocessing:** the correct `preprocess_input` is picked automatically for the chosen backbone.
- **Reproducible stratified split:** 70 / 15 / 15 train / validation / test per class, seed 42, created with `split-folders`.
- **Imbalance handling:** balanced class weights computed from the training split, plus per-class precision / recall / F1 and a full confusion matrix on the held-out test set.
- **Augmentation:** horizontal flip, small rotation, zoom and contrast on the training data only.

## Dataset

[Garbage Classification, 12 classes (Kaggle)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), one sub-folder per class. The dataset is **not included** in this repo. The notebook prints the class names and per-class image counts when you run it.

## Approach

1. Load the per-class folders and plot class counts and sample images.
2. Split into train / validation / test with `split-folders`.
3. Build `tf.data` pipelines with backbone-specific preprocessing and training-time augmentation.
4. Phase 1: frozen backbone + global average pooling, dropout, a 256-unit dense layer and a softmax head.
5. Phase 2: unfreeze the last 30 backbone layers and fine-tune at lr 1e-5.
6. Evaluate on the test set (accuracy, loss, classification report, confusion matrix).
7. Save the model as `waste_classifier.keras` and the class list as `class_names.json`.

## Results

None are recorded in the repo. After running, the notebook prints test accuracy and loss, a per-class classification report and a confusion matrix. Visually similar classes (for example the glass colours, or paper vs cardboard) are worth checking in the confusion matrix.

## Project structure

```
waste-sorting-cnn-transfer-learning/
├── waste_sorting_transfer_learning.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/waste-sorting-cnn-transfer-learning.git
cd waste-sorting-cnn-transfer-learning
pip install -r requirements.txt
jupyter notebook
```

**Data.** Download the dataset from Kaggle (a free account is needed), extract it, and set `DATA_DIR` in the config cell to the folder that contains the class sub-folders. A GPU runtime (Colab or Kaggle) is recommended. The notebook writes `data_split/`, `waste_classifier.keras` and `class_names.json` to the working directory.

## Next steps

- Run the notebook and record the results (test accuracy, per-class report, confusion matrix) here.
- Compare the three backbones under the same split and report them side by side.
- Check the dataset for duplicate or near-duplicate images, which can leak between the train and test splits.
- Add a small inference script or demo that loads `waste_classifier.keras` and `class_names.json`.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
