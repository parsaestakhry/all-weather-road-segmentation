# All-Weather Segmentation

Semantic segmentation for driving scenes in fog, night, rain and snow. SegFormer-B0, trained on clear-weather photos (Cityscapes) and adapted to bad weather (ACDC).

> **Status: work in progress, 11 of 20 steps done.** The baseline (run A) is trained and reaches **65.6% mIoU in clear weather**. Testing it in fog, night, rain and snow is next.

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
    class A,B,C done
    class D now
    class E,F,G,H,I todo
```

Green: done. Yellow: in progress. Gray: planned.

## Progress

| Phase | Step | Status |
|---|---|---|
| **1. Prepare the data** | 1. Get both datasets | ✅ |
| | 2. Check that every photo has a label | ✅ |
| | 3. Convert Cityscapes labels to 19 classes | ✅ |
| | 4. Check the labels by eye | ✅ |
| **2. Prove the setup works** | 5. Data loader | ✅ |
| | 6. Load SegFormer-B0 | ✅ |
| | 7. Training loop | ✅ |
| | 8. Train on 10 photos | ✅ |
| | 9. mIoU metric | ✅ |
| **3. Baseline (run A)** | 10. Augmentation, schedule, checkpoints | ✅ |
| | 11. Train on all 2,975 photos | ✅ |
| | 12. Test in clear and bad weather | 🔄 |
| **4. Handle bad weather** | 13. Hold out ACDC recordings for tuning | ⬜ |
| | 14. Run B: adapt without labels | ⬜ |
| | 15. Run C: train with labels | ⬜ |
| | 16. Compare A, B and C | ⬜ |
| **5. Deploy and present** | 17. Export to ONNX and TensorRT | ⬜ |
| | 18. Measure speed and accuracy | ⬜ |
| | 19. Demo and final write-up | ⬜ |
| | 20. Publish the results | ⬜ |

## Results

### Main results

mIoU on the validation sets. This table is filled in as each run finishes.

| Model | Clear | Fog | Night | Rain | Snow |
|---|---|---|---|---|---|
| **A.** Cityscapes only | 65.6% | – | – | – | – |
| **B.** + ACDC without labels | – | – | – | – | – |
| **C.** + ACDC with labels | – | – | – | – | – |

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

| | Cityscapes | ACDC |
|---|---|---|
| **Conditions** | Daytime, good weather | Fog, night, rain, snow |
| **Training photos** | 2,975 | 1,600 (400 per condition) |
| **Validation photos** | 500 | 406 (100 per condition, 106 for night) |
| **Photo size** | 2048×1024 | 1920×1080 |
| **Role here** | Learn what a street looks like | Measure the drop, then adapt |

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

| Setting | Value |
|---|---|
| Input | Random 512×1024 crops |
| Batch size | 8 |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 6e-5 encoder, 6e-4 head |
| Schedule | 1,000 warmup steps, then linear decay to 0 |
| Length | 20,000 steps |
| Precision | Mixed (FP16) |

### Phase 4: Handle bad weather

13. **Hold out some ACDC training recordings** for tuning. Whole recordings are held out, because neighboring frames look almost the same. The validation set is kept for the final scores.
14. **Run B, without ACDC labels.** Model A predicts labels for the bad-weather training photos. Only confident predictions are kept, and training continues on these together with Cityscapes.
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

- **SegFormer:** Xie et al., *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers*, NeurIPS 2021. [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
- **Cityscapes:** Cordts et al., *The Cityscapes Dataset for Semantic Urban Scene Understanding*, CVPR 2016. [arXiv:1604.01685](https://arxiv.org/abs/1604.01685)
- **ACDC:** Sakaridis et al., *ACDC: The Adverse Conditions Dataset with Correspondences for Semantic Driving Scene Understanding*, ICCV 2021. [arXiv:2104.13395](https://arxiv.org/abs/2104.13395)

## Author

Parsa Estakhri, M.Sc. Embedded Systems Engineering, University of Freiburg · [GitHub](https://github.com/parsaestakhry)
