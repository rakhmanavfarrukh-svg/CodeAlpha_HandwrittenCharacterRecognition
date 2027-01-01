# Handwritten Character Recognition

CodeAlpha Machine Learning Internship, Task 3.

A convolutional neural network that recognises handwritten letters A to Z, trained on EMNIST Letters. Upper and lower case count as the same letter.

## Results

Measured on the official test set of 20,800 images, which was not used for training or model selection.

| Metric | Score |
|---|---|
| Accuracy | **92.2%** |
| Correct letter in the top 2 guesses | 98.2% |
| Macro F1 | 0.921 |
| Parameters | 672,890 |

Most mistakes come from letters that look alike when handwritten: I and L (364 mix-ups) and G and Q (257). I is the hardest letter, with an F1 of 0.72.

![Predictions](results/predictions.png)
![Confusion matrix](results/confusion_matrix.png)
![Training curves](results/training_curves.png)

Training accuracy is lower than validation accuracy because augmentation and dropout make the task harder during training only.

## Watch it learn

![CNN training](results/training.gif)

The network's guesses for 12 test letters during the first two epochs. It starts at random, spends a while calling everything the same letter, then reaches 89% validation accuracy by step 877.

The early dip is probably caused by batch normalisation: at test time it uses running averages, which are still unreliable in the first few hundred steps. This is a separate recorded run of the same network; the full 7 epochs give the 92.2% above. [MP4 version](results/training.mp4). Made by `visualize_training.py`.

## How it works

1. **Data**: 124,800 training images, 28x28 grayscale. 10% are held out for validation.
2. **Augmentation**: small random rotations and shifts.
3. **Model**: two blocks of two convolutions with batch normalisation, max pooling and dropout, then a dense layer and softmax.
4. **Training**: 7 epochs with Adam and cosine learning-rate decay. The epoch with the best validation accuracy is kept. It takes about 20 minutes on a 2-core CPU.

## Run it

```bash
pip install -r requirements.txt
python train.py                            # downloads EMNIST (about 35 MB)
python predict.py samples/G_5351.png       # or a photo of one letter
```

`predict.py` handles dark ink on light paper as well as light on dark. It crops, scales and centres the letter like EMNIST does.

## Limitations

One letter per image: words and sentences would need segmentation or a sequence model such as a CRNN. Photos with shadows or lined paper may be read wrongly.

## Data

Cohen et al., *EMNIST: an extension of MNIST to handwritten letters*, 2017. Downloaded from a [GitHub copy](https://github.com/akshaybahadur21/Alphabet-Recognition-EMNIST).
