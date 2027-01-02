# All-Weather Segmentation

Semantic segmentation for driving scenes in fog, night, rain and snow. SegFormer-B0, trained on clear-weather photos (Cityscapes) and adapted to bad weather (ACDC).

> **Status: work in progress, 14 of 20 steps done.** After fixing an augmentation padding bug, the baseline (run A v2) reaches **66.6% mIoU in clear weather**, **35–40% in fog, rain and snow**, and **11.2% at night**. Self-training with ClassMix and strong augmentation (run B v2, no ACDC training labels) lifts **fog to 42.0% (+1.7)** and **snow to 35.8% (+1.1)**. Training the supervised upper bound (run C) is next.

## The question

A segmentation model gives every pixel a class, such as road, car or person. Models trained on clear, daytime photos often fail when it is hard to see, which is exactly when a car needs them most.

This project asks:

1. **How much** does a clear-weather model lose in fog, night, rain and snow?
2. **How much can be recovered** without labeling any bad-weather photos by hand?
3. **Does INT8 quantization** hurt bad-weather accuracy more than clear-weather accuracy?

## Pipeline

```mermaid
flowchart TD
    A["1. Prepare data<br/>19 shared classes"] --> B["2. Sanity test<br/>10 photos"]
    B --> C["3. Run A: baseline<br/>Cityscapes only"]
    C --> D["Test in clear weather<br/>and in fog, night, rain, snow"]
    D --> E["4. Run B: adapted<br/>+ ACDC without labels"]
    D --> F["4. Run C: upper bound<br/>+ ACDC with labels"]
    E --> G["Compare A, B and C"]
    F --> G
    G --> H["5. Export<br/>ONNX, TensorRT FP16 and INT8"]
    H --> I["Demo and final results"]

    classDef done fill:#2e7d32,stroke:#1b5e20,color:#ffffff
    classDef now fill:#f9a825,stroke:#f57f17,color:#000000
    classDef todo fill:#eceff1,stroke:#90a4ae,color:#000000
    class A,B,C,D,E done
    class F now
    class G,H,I todo
```

Green: done. Yellow: next. Gray: planned.

## Progress

| Phase                        | Step                                       | Status |
| ---------------------------- | ------------------------------------------ | ------ |
| **1. Prepare the data**      | 1. Get both datasets                       | ✅     |
|                              | 2. Check that every photo has a label      | ✅     |
|                              | 3. Convert Cityscapes labels to 19 classes | ✅     |
|                              | 4. Check the labels by eye                 | ✅     |
| **2. Prove the setup works** | 5. Data loader                             | ✅     |
|                              | 6. Load SegFormer-B0                       | ✅     |
|                              | 7. Training loop                           | ✅     |
|                              | 8. Train on 10 photos                      | ✅     |
|                              | 9. mIoU metric                             | ✅     |
| **3. Baseline (run A)**      | 10. Augmentation, schedule, checkpoints    | ✅     |
|                              | 11. Train on all 2,975 photos              | ✅     |
|                              | 12. Test in clear and bad weather          | ✅     |
| **4. Handle bad weather**    | 13. Hold out ACDC recordings for tuning    | ✅     |
|                              | 14. Run B: adapt without labels            | ✅     |
|                              | 15. Run C: train with labels               | ⬜     |
|                              | 16. Compare A, B and C                     | ⬜     |
| **5. Deploy and present**    | 17. Export to ONNX and TensorRT            | ⬜     |
|                              | 18. Measure speed and accuracy             | ⬜     |
|                              | 19. Demo and final write-up                | ⬜     |
|                              | 20. Publish the results                    | ⬜     |

## Results

### Main results

mIoU on the validation sets. This table is filled in as each run finishes.

| Model                        | Clear | Fog   | Night | Rain  | Snow  |
| ---------------------------- | ----- | ----- | ----- | ----- | ----- |
| **A.** Cityscapes only (v2)  | 66.6% | 40.3% | 11.2% | 36.1% | 34.7% |
| **B.** + ACDC without labels (v2) | 65.2% | 42.0% | 10.1% | 35.9% | 35.8% |
| **C.** + ACDC with labels    | –     | –     | –     | –     | –     |

### Run A in clear weather

Trained for 20,000 steps on Cityscapes only, then scored on all 500 Cityscapes validation photos at full size (2048×1024). The model never saw these photos during training.

**mIoU 65.6%, accuracy 94.4%**

```mermaid
xychart-beta horizontal
    title "Run A: IoU per class on Cityscapes validation (%)"
    x-axis ["road", "sky", "vegetation", "car", "building", "sidewalk", "person", "bicycle", "traffic sign", "terrain", "bus", "traffic light", "pole", "truck", "fence", "rider", "motorcycle", "wall", "train"]
    y-axis "IoU (%)" 0 --> 100
    bar [97.1, 93.2, 91.3, 90.8, 89.3, 78.5, 74.8, 71.2, 67.1, 60.9, 59.9, 53.4, 51.3, 45.6, 44.9, 44.6, 44.4, 44.2, 43.4]
```

- **Strongest:** road, sky, vegetation, car and building, all at 89% or more. They are large and common.
- **Weakest:** train, wall, motorcycle, rider, fence and truck, all between 43% and 46%.
- Thin objects are also hard: pole reaches 51.3% and traffic light 53.4%.
- Accuracy is much higher than mIoU because large classes such as road cover most of the pixels, while mIoU counts every class equally.

### Run A in bad weather

The same model, without any further training, scored on the ACDC validation photos at full size (1920×1080). It never saw a bad-weather photo during training.

| Condition          | Photos | mIoU  | Change from clear (points) | Accuracy |
| ------------------ | ------ | ----- | -------------------------- | -------- |
| Clear (Cityscapes) | 500    | 65.6% | –                          | 94.4%    |
| Fog                | 100    | 32.9% | −32.7                      | 72.2%    |
| Rain               | 100    | 31.0% | −34.6                      | 77.2%    |
| Snow               | 100    | 30.8% | −34.8                      | 72.1%    |
| Night              | 106    | 7.6%  | −58.0                      | 36.7%    |

- **Fog, rain and snow cost about half of the mIoU.** The three are within about 2 points of each other.
- **Night is by far the hardest.** Only road, building and vegetation score above 20%, and sky falls from 93.2% to 0.1%.
- **Even road suffers.** It drops from 97.1% to 47–50% in fog, rain and snow, and to 31.9% at night.
- **Sidewalk nearly disappears** at night (1.0%) and stays at 10–12% in rain and snow.
- **Weather may not explain the whole drop.** ACDC was also recorded in different places and with a different camera than Cityscapes. This test does not separate these effects.

#### Example predictions

The first validation photo of each condition, with its label and the output of run A. Black pixels in the label are ignored in the scores.

![Photo, label and run A prediction for one fog, snow, night and rain scene](plots/output_run_a_v1.png)

In these examples, the model often mistakes other areas for road (purple): parts of the sky in fog, the snowy sidewalk, the wet grass and a nearby car in rain, and almost the whole image at night.

<details>
<summary><b>IoU per class in every condition</b></summary>

| Class         | Clear | Fog   | Night | Rain  | Snow  |
| ------------- | ----- | ----- | ----- | ----- | ----- |
| road          | 97.1% | 49.0% | 31.9% | 49.7% | 47.3% |
| sky           | 93.2% | 81.1% | 0.1%  | 89.8% | 72.0% |
| vegetation    | 91.3% | 55.5% | 20.8% | 69.7% | 71.3% |
| car           | 90.8% | 59.4% | 18.9% | 58.2% | 55.5% |
| building      | 89.3% | 51.4% | 24.4% | 59.7% | 59.0% |
| sidewalk      | 78.5% | 29.5% | 1.0%  | 11.5% | 10.2% |
| person        | 74.8% | 28.3% | 6.1%  | 47.5% | 24.5% |
| bicycle       | 71.2% | 37.2% | 2.2%  | 9.2%  | 26.1% |
| traffic sign  | 67.1% | 35.2% | 7.4%  | 42.5% | 33.0% |
| terrain       | 60.9% | 23.9% | 2.1%  | 13.9% | 0.2%  |
| bus           | 59.9% | 1.6%  | 0.0%  | 11.6% | 4.8%  |
| traffic light | 53.4% | 40.8% | 9.3%  | 26.2% | 38.6% |
| pole          | 51.3% | 16.1% | 7.7%  | 27.0% | 27.0% |
| truck         | 45.6% | 3.6%  | 1.5%  | 20.3% | 3.2%  |
| fence         | 44.9% | 4.5%  | 2.7%  | 8.9%  | 20.8% |
| rider         | 44.6% | 38.9% | 6.9%  | 3.2%  | 1.5%  |
| motorcycle    | 44.4% | 5.5%  | 0.2%  | 8.8%  | 36.4% |
| wall          | 44.2% | 14.6% | 0.3%  | 10.3% | 9.9%  |
| train         | 43.4% | 49.9% | 1.2%  | 21.0% | 44.4% |

</details>

#### Augmentation bug diagnosis (Run A vs Run A v2)

Inspecting the night error plots and running a quick pseudo-label check on ACDC `train` revealed that Run A predicted **96.6% of a night scene as `road` at 1.000 median confidence** — making confidence-based pseudo-labeling impossible for night.

Tracing the training augmentation exposed two bugs working together:

1. **Swapped `ScaleJitter` size:** `target_size=(1024, 2048)` scaled photos by **0.25–1.0×** instead of **0.5–2.0×**, so about a third of random crops needed padding.
2. **Wrong mask fill value:** `RandomCrop(..., fill=0)` padded both the image and the label with `0` — black pixels in the photo, but class `0` (**`road`**) in the label instead of `255` (`ignore`). Roughly **14% of training pixels** were black padding labeled as road, teaching the model to treat dark areas as road.

For **Run A v2**, the transform is fixed (`target_size=(2048, 1024)` and `fill={tv_tensors.Mask: 255, "others": 0}`), paired with cosine learning-rate decay (down to 1% of peak LR) and gradient clipping (`max_norm=1.0`). Fixing the augmentation bug lifted **every single condition** — especially bad weather (`+7.4` fog, `+3.6` night, `+5.1` rain, `+3.9` snow, and `+1.0` clear):

| Run | Clear | Fog | Night | Rain | Snow |
| --- | ----- | --- | ----- | ---- | ---- |
| **Run A** (original, padding bug) | 65.6% | 32.9% | 7.6% | 31.0% | 30.8% |
| **Run A v2** (fixed) | **66.6%** | **40.3%** | **11.2%** | **36.1%** | **34.7%** |

**Night & rain pseudo-label sanity check (same ACDC `train` sample):**

- **Original Run A (night):** `road` 96.6%, `building` 2.1%, `vegetation` 0.9%, `sidewalk` 0.1%, median confidence `1.000` (`>0.9`: 88.3%).
- **Run A v2 (night):** `road` 66.8%, `building` 19.2%, `vegetation` 8.7%, `sidewalk` 4.6%, median confidence `0.934` (`>0.9`: 55.3%) — better calibrated and no longer collapsing the whole frame into `road`. On the rain sample, false-positive `road` also dropped (`45.2% → 15.1%`) as `terrain` (`2.5% → 18.6%`) and `sidewalk` (`1.2% → 5.7%`) were recovered.

Example predictions from **Run A v2** on the same four validation scenes (for direct comparison with the original Run A plot above):

![Photo, label and run A v2 prediction for one fog, snow, night and rain scene](plots/output_run_a_v2.png)

### Run B: adapting without ACDC training labels

Starting from Run A v2's weights, the model was adapted on mixed batches of **4 Cityscapes `train` crops (real labels) + 4 ACDC `train` crops (confidence-filtered pseudo-labels)** without training on any real ACDC labels. *(Note: the 186 held-out ACDC `train` labels were used to pick settings and select the best checkpoint, so Run B is not completely label-free.)*

| Run | Clear (mIoU / acc) | Fog | Night | Rain | Snow |
| --- | --- | --- | --- | --- | --- |
| **Run A v2** (baseline) | **66.6%** / 94.3% | 40.3% / 82.8% | **11.2%** / 46.6% | **36.1%** / 81.9% | 34.7% / 77.3% |
| **Run B v1** (naive pseudo, step 6000) | 65.4% / 94.1% | 38.8% / 79.0% | 9.7% / 40.9% | 35.7% / 79.5% | 34.8% / 74.9% |
| **Run B v2** (ClassMix + strong aug, step 1500) | 65.2% / 94.1% | **42.0%** / **85.9%** | 10.1% / 45.2% | 35.9% / **83.0%** | **35.8%** / **80.4%** |

- **Why Run B v1 dipped:** Training directly on noisy pseudo-labels with equal 1:1 loss weight and mild color jitter caused confirmation bias — the model memorized Run A v2's mistakes and drifted down on holdout (`28.0% → 24.6%`).
- **What fixed it in Run B v2:** Combining **ClassMix** (pasting half of each Cityscapes crop's real classes onto the paired ACDC crop), **strong photometric augmentation** (`ColorJitter(0.4, 0.4, 0.4, 0.1)`, `RandomGrayscale(p=0.2)`, `GaussianBlur`), **0.5× ACDC loss weight** (`loss_cs + 0.5 * loss_acdc`), and gentler LRs (`1e-5` encoder / `1e-4` head) reversed the drift.
- **Where it wins:** Without a single ACDC training label, Run B v2 gained **+1.7 mIoU (+3.1% accuracy) in fog** and **+1.1 mIoU (+3.1% accuracy) in snow**, and beat naive Run B v1 on every condition (`+3.2` fog, `+0.4` night, `+0.2` rain, `+1.0` snow).
- **Where pseudo-labeling hits its limit:** Night stayed at `10.1%` (vs `11.2%` baseline) because Run A v2's night pseudo-labels have `0%` sky and heavy `road` bias — ClassMix can refine classes where the teacher has signal, but cannot invent missing night-sky supervision from scratch.

<details>
<summary><b>Run B v2 IoU per class in every condition</b></summary>

| Class         | Clear | Fog   | Night | Rain  | Snow  |
| ------------- | ----- | ----- | ----- | ----- | ----- |
| road          | 97.0% | 78.3% | 43.1% | 59.2% | 54.7% |
| sidewalk      | 78.2% | 49.3% | 9.6%  | 28.0% | 20.0% |
| building      | 88.7% | 64.9% | 40.0% | 57.0% | 63.0% |
| wall          | 37.1% | 18.6% | 0.1%  | 11.4% | 9.9%  |
| fence         | 43.9% | 10.4% | 1.6%  | 7.9%  | 16.1% |
| pole          | 50.5% | 26.9% | 14.8% | 32.5% | 32.2% |
| traffic light | 54.8% | 47.1% | 12.5% | 30.8% | 43.0% |
| traffic sign  | 67.3% | 44.0% | 6.1%  | 49.9% | 40.3% |
| vegetation    | 91.0% | 75.0% | 17.2% | 83.1% | 76.1% |
| terrain       | 60.0% | 38.0% | 0.1%  | 31.5% | 0.4%  |
| sky           | 92.0% | 97.5% | 0.0%  | 97.9% | 95.9% |
| person        | 73.3% | 39.5% | 8.2%  | 49.5% | 22.2% |
| rider         | 40.3% | 39.3% | 6.9%  | 0.0%  | 0.4%  |
| car           | 90.1% | 66.9% | 26.0% | 69.3% | 66.0% |
| truck         | 41.5% | 9.8%  | 2.1%  | 24.1% | 19.6% |
| bus           | 58.5% | 3.3%  | 0.0%  | 17.3% | 6.6%  |
| train         | 53.4% | 50.2% | 0.0%  | 14.3% | 52.0% |
| motorcycle    | 50.7% | 5.4%  | 0.6%  | 8.7%  | 31.5% |
| bicycle       | 70.5% | 33.0% | 3.8%  | 10.0% | 31.1% |

</details>

### Sanity test: 10 training photos

Before a long training run, the model was trained on only 10 Cityscapes photos and then scored on **those same photos**. A working pipeline should nearly memorize them.

**Accuracy 97.3%, mIoU 82.3%**

```mermaid
xychart-beta horizontal
    title "IoU per class on the 10 training photos (%)"
    x-axis ["road", "sky", "building", "vegetation", "car", "sidewalk", "bus", "terrain", "fence", "wall", "person", "traffic sign", "bicycle", "rider", "traffic light", "pole", "motorcycle"]
    y-axis "IoU (%)" 0 --> 100
    bar [99.0, 95.7, 94.6, 94.2, 93.9, 93.2, 91.5, 89.5, 84.6, 82.5, 81.6, 80.2, 77.8, 70.3, 68.5, 52.7, 48.7]
```

- **These are not benchmark results.** The model had already seen these photos. The test only shows that the data, model, loss, training loop and metric work together.
- Truck and train do not appear in the 10 photos, so they are left out of the average.
- Thin and small classes, such as poles, score lowest. The photos were halved in size for this test, and the model predicts on a grid 4 times coarser than its input.

## Data

|                       | Cityscapes                     | ACDC                                   |
| --------------------- | ------------------------------ | -------------------------------------- |
| **Conditions**        | Daytime, good weather          | Fog, night, rain, snow                 |
| **Training photos**   | 2,975                          | 1,600 (400 per condition)              |
| **Validation photos** | 500                            | 406 (100 per condition, 106 for night) |
| **Photo size**        | 2048×1024                      | 1920×1080                              |
| **Role here**         | Learn what a street looks like | Measure the drop, then adapt           |

Both use the same 19 evaluation classes, so one model can be tested on both without changes. Pixels marked 255 have no class. They are ignored in the loss and in every score.

**The datasets are not included in this repository.** Download them from [Cityscapes](https://www.cityscapes-dataset.com/) and [ACDC](https://acdc.vision.ee.ethz.ch/) after accepting their terms, then arrange them like this:

```text
data/
├── cityscapes/
│   ├── leftImg8bit/{train,val}/<city>/*_leftImg8bit.png
│   └── gtFine/{train,val}/<city>/*_gtFine_labelTrainIds.png
└── acdc/
    ├── rgb_anon/{fog,night,rain,snow}/{train,val}/<recording>/*_rgb_anon.png
    └── gt/{fog,night,rain,snow}/{train,val}/<recording>/*_gt_labelTrainIds.png
```

## Method, step by step

### Phase 1: Prepare the data

1. **Get both datasets** and place them on the local disk of the training machine. Reading thousands of small files from network storage is slow.
2. **Check the files.** Every photo must have a matching label, and the counts must match the table above.
3. **Convert the Cityscapes labels.** The original files use a larger set of class numbers. The official `cityscapesscripts` tool converts them to the 19 training classes. ACDC already ships labels in this format.

   ```bash
   pip install cityscapesscripts

   # The converter finds the dataset through this variable
   export CITYSCAPES_DATASET=/path/to/data/cityscapes

   # Writes a _labelTrainIds.png file next to every original label
   csCreateTrainIdLabelImgs
   ```

4. **Check the labels by eye.** Labels are colored and drawn over their photos. Wrong labels do not cause an error; they only ruin the training silently.

### Phase 2: Prove the setup works

5. **Data loader.** Loads a photo and its label, resizes them, and normalizes the photo with ImageNet statistics. Photos are resized with bilinear interpolation. Labels use nearest-neighbor, because blending class numbers would invent wrong classes.
6. **Model.** SegFormer-B0 (about 3.7 million parameters), starting from `nvidia/mit-b0`. The encoder is pretrained on ImageNet only, and the segmentation head starts from random weights. No weights trained on Cityscapes are used.
7. **Training loop.** The model's scores are enlarged to the label size, compared with the label using cross-entropy, and used to update the weights with AdamW.
8. **Sanity test on 10 photos.** If the model cannot nearly memorize 10 photos, the code has a bug. Finding it here takes minutes instead of hours.
9. **mIoU metric.** For each class, the overlap between prediction and label is divided by their combined area. Pixel counts are added up over all photos before dividing, then averaged over the classes. Unlike pixel accuracy, mIoU gives a small class such as "person" the same weight as "road".

### Phase 3: Baseline (run A)

10. **Augmentation, schedule and checkpoints.** Random scaling (0.5–2.0), 512×1024 crops, horizontal flips and mild color changes. No artificial fog or rain is added, so the baseline stays a pure clear-weather model.
11. **Full training** on all 2,975 Cityscapes training photos.
12. **Evaluation** on Cityscapes validation, and on ACDC fog, night, rain and snow separately. The gap between them is the problem this project tries to solve.

| Setting       | Value                                      |
| ------------- | ------------------------------------------ |
| Input         | Random 512×1024 crops                      |
| Batch size    | 8                                          |
| Optimizer     | AdamW, weight decay 0.01                   |
| Learning rate | 6e-5 encoder, 6e-4 head                    |
| Schedule      | 1,000 warmup steps, then linear decay to 0 |
| Length        | 20,000 steps                               |
| Precision     | Mixed (FP16)                               |

### Phase 4: Handle bad weather

13. **Hold out some ACDC training recordings** for tuning. Whole recordings are held out, because neighboring frames look almost the same. The validation set is kept for the final scores. Both runs B and C share this fixed split (1,414 train / 186 holdout, 11.6% overall):

    | Condition | Held-out recordings                | Holdout    | Train |
    | --------- | ---------------------------------- | ---------- | ----- |
    | Fog       | `GOPR0475`, `GP010475`, `GP020475` | 45 (11.2%) | 355   |
    | Night     | `GP020397`                         | 44 (11.0%) | 356   |
    | Rain      | `GOPR0402`                         | 54 (13.5%) | 346   |
    | Snow      | `GOPR0122`, `GP010122`             | 43 (10.8%) | 357   |

14. **Run B, without ACDC labels.** Model A v2 predicts labels for the 1,414 bad-weather training photos (2.93B pixels). To keep rare/thin classes alive without admitting noisy guesses, a `(19, 100)` confidence histogram computes a separate **top-50% cutoff (`p_keep = 0.50`)** per class, clamped to **`[0.50, 0.95]`**. Pixels below their class cutoff are set to `255` (`ignore`), and training continues on these pseudo-labels together with Cityscapes.

    <details>
    <summary><b>Per-class pseudo-label confidence cutoffs (Run A v2)</b></summary>

    | Class | Pixel share | Raw top-50% | Cutoff (clamped) |
    | --- | --- | --- | --- |
    | road | 28.6% | 0.98 | 0.95 |
    | sidewalk | 3.2% | 0.60 | 0.60 |
    | building | 28.9% | 0.92 | 0.92 |
    | wall | 0.9% | 0.52 | 0.52 |
    | fence | 0.2% | 0.53 | 0.53 |
    | pole | 0.3% | 0.61 | 0.61 |
    | traffic light | 0.1% | 0.70 | 0.70 |
    | traffic sign | 0.2% | 0.66 | 0.66 |
    | vegetation | 13.5% | 0.90 | 0.90 |
    | terrain | 1.0% | 0.63 | 0.63 |
    | sky | 20.9% | 0.99 | 0.95 |
    | person | 0.0% | 0.51 | 0.51 |
    | rider | 0.0% | 0.51 | 0.51 |
    | car | 1.6% | 0.81 | 0.81 |
    | truck | 0.3% | 0.60 | 0.60 |
    | bus | 0.2% | 0.60 | 0.60 |
    | train | 0.2% | 0.82 | 0.82 |
    | motorcycle | 0.0% | 0.49 | 0.50 |
    | bicycle | 0.0% | 0.51 | 0.51 |

    </details>

15. **Run C, with ACDC labels.** The same setup with the real labels. This shows the best result that could be expected.
16. **Compare A, B and C** by weather and by class. The closer B gets to C, the less hand labeling is needed.

### Phase 5: Deploy and present

17. **Export** the best model to ONNX, then to TensorRT in FP16 and INT8.
18. **Measure** mIoU, time per image and file size for each version. The main question is whether INT8 hurts night and fog more than clear weather, and whether adding bad-weather photos to the calibration set helps.
19. **Demo:** the baseline and the adapted model side by side.
20. **Publish** the final results and lessons learned.

## Limitations

- This is a perception project. It does not plan a path or control a vehicle.
- Each photo is processed on its own, without using neighboring video frames.
- It is a research and learning project and must not be used for real driving.

## References

- **SegFormer:** Xie et al., _SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers_, NeurIPS 2021. [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
- **Cityscapes:** Cordts et al., _The Cityscapes Dataset for Semantic Urban Scene Understanding_, CVPR 2016. [arXiv:1604.01685](https://arxiv.org/abs/1604.01685)
- **ACDC:** Sakaridis et al., _ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding_, ICCV 2021. [arXiv:2104.13395](https://arxiv.org/abs/2104.13395)

## Author

Parsa Estakhri, M.Sc. Embedded Systems Engineering, University of Freiburg · [GitHub](https://github.com/parsaestakhry)
