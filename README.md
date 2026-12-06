# Gym exercise recognition: own CNN vs. transfer learning

**Project 2: convolutional networks and transfer learning for image classification**
Iliya Kuznetsov (s33257)

The task is to recognise which of **22 gym exercises** is shown in a photo, and to compare three approaches:

1. **Own CNN**, trained from scratch.
2. **Feature extraction:** a pretrained ResNet-18 with a frozen backbone, where only a new classification head is trained.
3. **Partial fine-tuning:** the same ResNet-18, with its last block (`layer4`) also trained.

**Experiment:** the effect of **training set size** (25%, 50% and 100% of the training data).

---

## Data

- **Dataset:** Kaggle [*Workout/Exercise Images*](https://www.kaggle.com/datasets/hasyimabdillah/workoutexercises-images) (CC BY-NC-SA 4.0). 13,853 images in 22 classes (bench press, squat, deadlift, pull up, plank, …), 512–993 images per class.
- **`sample_data/`** contains 10 example images per exercise, each from a different video where possible (plank has only 7 videos). The full dataset isn't included because of its size (~850 MB).
- **Most images are frames cut from videos.** The filename encodes the video (`squat_2600201.jpg` is video 26, frame 20), and neighbouring frames are almost identical.
- **The split is by video, not by image,** 70/15/15 per class. A random split would put near-identical frames into both train and test, so test accuracy would mostly measure memorisation.

  | Split | Images | Videos/groups |
  |---|---|---|
  | train | 9,695 | ~490 |
  | validation | 2,082 | ~295 |
  | test | 2,076 | ~315 |

- **Smaller training sets** (25% and 50%) also keep **whole videos**. Dropping individual frames would barely remove any information.
- **Preprocessing:** images resized to 160×160 and normalised with ImageNet mean/std. Light augmentation (random crop, horizontal flip) is used for training only.

## The three solutions

| | Model | What is trained | Trainable / total params | Training |
|---|---|---|---|---|
| 1 | **Own CNN**: 4 × [conv 3×3 → BatchNorm → ReLU → max-pool], channels 32→64→128→256, global average pooling, linear layer | everything | 394,550 / 394,550 | 20 epochs, Adam, lr 1e-3 |
| 2 | **ResNet-18 (ImageNet), frozen backbone** + new linear head | head only | 11,286 / 11.2M | 10 epochs, Adam, lr 1e-3 |
| 3 | **Solution 2 + `layer4` unfrozen** | last block + head | 8.4M / 11.2M | +10 epochs, Adam, lr 1e-4 |

Implementation notes:
- **Solution 3 starts from solution 2's trained head.** A random head would send large, noisy gradients into the pretrained weights and damage them. The small learning rate (1e-4) protects them for the same reason.
- **Frozen BatchNorm layers are kept in eval mode.** Otherwise they would keep updating their running statistics and the backbone wouldn't really be frozen.
- **All models keep the weights from their best validation epoch.**
- **Fixed seed 42.** Run on an RTX 5060 Ti.

## Results

### Comparison at 100% training data

| Approach | Test accuracy | Trainable params | Training time | Inference |
|---|---|---|---|---|
| Own CNN | 52.1% | 394,550 | 179 s | 0.16 ms/image |
| Frozen + head | 55.2% | **11,286** | **83 s** | 0.25 ms/image |
| Fine-tuned | **60.8%** | 8,405,014 | 166 s* | 0.25 ms/image |

\* head stage (83 s) + fine-tuning stage (82 s): the full cost of getting solution 3.

The majority-class baseline is ~7%.

### Effect of training set size (test accuracy)

| Training images | Own CNN | Frozen + head | Fine-tuned |
|---|---|---|---|
| 2,360 (25%) | 27.3% | 35.3% | **46.8%** |
| 4,636 (50%) | 41.5% | 51.0% | **53.9%** |
| 9,695 (100%) | 52.1% | 55.2% | **60.8%** |

![Accuracy vs. training size](figures/training_size.png)

### Training curves (100% data)

![Training curves](figures/curves.png)

### Confusion matrix (fine-tuned model, test set)

![Confusion matrix](figures/confusion_matrix.png)

## Analysis

1. **Pretraining helps most when data is scarce.** At 25%, the own CNN reaches 27% while fine-tuning reaches 47%, a 20-point gap. At 100% the gap shrinks to 9 points. The own CNN gains the most from extra data (+25 points), because it has to learn every feature itself.
2. **Fine-tuning beats feature extraction at every size, and by the most at 25%** (+11.5 points). ImageNet is about objects, not human poses, so the last block's features need adapting. Even 2,360 images are enough to adapt one block when the learning rate is small.
3. **Feature extraction is the cheapest option.** It trains 35× fewer parameters than the own CNN, and in less than half the time, because it needs fewer epochs. The time per epoch is similar for all models (~8–9 s), probably because loading and decoding the JPEGs dominates, not the model itself.
4. **Inference:** the own CNN is the fastest (0.16 ms vs. 0.25 ms) and 28× smaller in total parameters. Solutions 2 and 3 have the same inference cost, because freezing changes what *trains*, not what *runs*.
5. **All models overfit strongly.** Training accuracy reaches 98–100% while validation accuracy stays at 57–67%. The own CNN's validation loss even rises (it becomes overconfident). Even the frozen model, with only 11k trainable parameters, reaches 99% training accuracy. **The bottleneck is the number of distinct videos (~490 for training), not model size:** the models memorise each video's person, background and camera angle.
6. **Typical errors** (confusion matrix):
   - **plank → push up:** the same body position (a push-up's top position *is* a plank), and plank has only 7 source videos.
   - **decline bench press → shoulder press:** only 12 source videos.
   - **shoulder press ↔ chest fly machine.**
   - **t bar row → lateral raises.**

   Exercises that look distinctive in a single frame are recognised best: russian twist, push up, lat pulldown, tricep pushdown, barbell biceps curl.

## Recommendations

| Use… | When | In this project |
|---|---|---|
| **Own network** | Lots of diverse data. A domain far from ImageNet (X-rays, spectrograms, satellite images). A small, fast model is needed (mobile, embedded). | Lost at every size, but the smallest and fastest model, and the one that improves most with more data. |
| **Feature extraction** | Little data or compute; a quick, strong baseline; many tasks sharing one backbone (only a small head per task). | 2nd at every size, trained in 83 s with 11k parameters. |
| **Fine-tuning** | A moderate amount of data, accuracy matters, and the target images differ somewhat from the pretraining data. Needs a small learning rate. | **Best at every size.** The recommended choice here. |

## Limitations

- **A single seed:** differences of 2–3 points may be noise.
- **The test set comes from only ~315 videos/groups.** Some classes have only ~4–6 test videos, so per-class results vary a lot.
- **Single frames lose motion.** Some exercises are only distinguishable by movement, which video models (or several frames) would capture.

## How to run

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install pandas matplotlib
python gym_cnn.py
```

Expects `data/<exercise name>/*.jpg`. It runs all 9 trainings (~15–25 min on a GPU), prints the tables, and saves `results.csv` and `figures/`.

| Function | Purpose |
|---|---|
| `video_id`, `split_by_video`, `subset_by_video` | video-grouped 70/15/15 split; training subsets by whole videos |
| `SmallCNN` | solution 1 |
| `frozen_resnet`, `unfreeze_last_block` | solutions 2 and 3 |
| `set_train_mode` | train mode, but frozen BatchNorm stays in eval |
| `train` | one Adam + cross-entropy loop for all models; keeps the best validation epoch |
| `predict`, `inference_ms`, `count_params` | the measures |
| `plot_curves`, `plot_size`, `plot_confusion` | the figures |
