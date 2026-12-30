# Surface Crack Classification | 4 Neural Network Models

Binary image classification (Cracked / Non Cracked) comparing a feed-forward network, an LSTM,
a CNN and a pretrained CNN (MobileNetV2) in TensorFlow/Keras.

## Results (test set, "Cracked" is the positive class)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **CNN** | **92.5%** | 0.94 | 0.80 | 0.86 |
| RNN (LSTM) | 89.1% | 0.93 | 0.69 | 0.79 |
| CNN + pretrained MobileNetV2 | 88.5% | 0.93 | 0.66 | 0.77 |
| FFNN (baseline) | 84.5% | - | - | - |

Always predicting "Non Cracked" scores about 70%.

![Model comparison](reports/figures/model_comparison.png)
![Confusion matrices](reports/figures/confusion_matrices.png)

Notes:
- The RNN uses 64x64 inputs and its own stratified 70/15/15 split (same seed).
- The FFNN figure is the first baseline run; the later tuned FFNN configuration (dropout 0.3) did not
  learn and scored 70.2%.
- Fine-tuning the MobileNetV2 layers mostly failed to beat the constant guess, so the final
  pretrained model keeps the backbone frozen.

## Data

About 96K surface images from Kaggle (94,479 after removing duplicates and conflicting labels),
30% cracked. The dataset is not included. Place the `Cracked` and `Non Cracked` folders in `data/`
and set `DATADIR` in the notebook to that folder.

![Samples](reports/figures/samples.png)

## Method

Grayscale 200x200 images, duplicate removal, stratified 70/15/15 split, class weights, and
one-at-a-time sweeps over batch size, depth, dropout, optimizer, weight decay, learning rate
and scheduler.

## Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/crack_classification_4_models.ipynb
```
