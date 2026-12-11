# DSCI 552 Final Project — Transfer Learning for Image Classification

**Gina Mao** · GitHub username: ruoxuanm116 · USC ID: 8885483334

Seven-class scene classification (buildings, desert, forest, glacier, mountain, sea, street) using ImageNet-pretrained
**ResNet50, ResNet101, EfficientNetB0 and VGG16** as frozen feature extractors; only the new last layers are trained.

## Files

| File | Content |
|---|---|
| `Mao_Gina_FinalProject.ipynb` | **Main submission** — executed notebook with all code, outputs, plots, metric tables and the discussion |
| `transfer_learning.py` | Training script (same code as in the notebook) |
| `results/` | Training log, per-epoch histories, training/validation curves, metrics (`metrics.json`, `metrics_table.csv`), predicted probabilities, best head weights |
| `requirements.txt` | Python packages used |

## Method (summary)

- Images resized to 224×224; labels one-hot encoded; 20 % of each class of the training set held out as validation set.
- Training-set augmentation: random crop, zoom, rotation, horizontal flip, contrast, translation.
- Backbone (all layers frozen) → global-average-pooled features (the original penultimate layer for ResNet/EfficientNet; 512-d last-conv-block features for VGG16) → Dense(256, ReLU, L2) → BatchNorm → Dropout(0.2) → Dense(7, softmax).
- Adam optimizer, categorical (multinomial) cross-entropy, batch size 32, up to 50 epochs, early stopping on validation loss
  (patience 10) keeping the weights with the lowest validation loss.
- Keras does not provide a "ResNet100"; ResNet101 is used. Keras 3 runs on the PyTorch backend.

## Test-set results (macro averages)

| Model | Precision | Recall | F1 | AUC | Accuracy |
|---|---|---|---|---|---|
| ResNet101 | 0.934 | 0.935 | **0.934** | 0.995 | **0.932** |
| ResNet50 | 0.932 | 0.934 | 0.933 | **0.996** | 0.930 |
| EfficientNetB0 | 0.921 | 0.921 | 0.920 | 0.994 | 0.917 |
| VGG16 | 0.905 | 0.906 | 0.905 | 0.990 | 0.903 |

Training and validation metrics and the full discussion are in the notebook.

## Reproducing

The dataset is not included (size). Place it as:

```
Data/seg_train/seg_train/<class>/*.jpg
Data/seg_test/<class>/*.jpg
```

Then:

```bash
pip install -r requirements.txt
python transfer_learning.py --epochs 50 --patience 10 --batch 32 --no-wandb
```

and open `Mao_Gina_FinalProject.ipynb` (or set `RETRAIN = True` in the notebook to train from inside it).
