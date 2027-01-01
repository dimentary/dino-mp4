# What survived distillation?

The film uses selected examples. These are custom evaluations at low resolution. Some splits guided development, so the results are exploratory.

## Frozen features

![Five frozen vision backbones on two datasets at fixed and selected input sizes](transfer.png)

The 645,920-parameter convolutional student learned compressed DINOv3 features from 27,721 COCO, DUTS and DAVIS crops. I froze it and trained a separate linear classifier for each representation, using 60,160 labeled points on the same 470 Stanford Background photos. Each classifier ran outside the decoder. The student's classifier has 264 coefficients including biases.

I used 102 Stanford development images to select input sizes and probe settings. Removing an exact training duplicate left 142 Stanford test images. I transferred each classifier unchanged to 870 outdoor images from ADE20K validation. The eight classes have approximate correspondences across datasets. The ADE20K labels were excluded from training these probes. The film's separately trained segmentation head did use ADE20K training data.

All models started from 224 × 112 images. The fixed comparison uses those directly. The selected comparison allows resizing, with 224 × 112 for the student, 448 × 224 for the MobileNets, 784 × 392 for DINOv2 Small and 896 × 448 for DINOv3 Small. The transformer probes use final patch tokens. MobileNet probes combine four intermediate feature grids.

For each class, pool the confusion matrices before computing intersection over union. Average across the eight classes. At the selected sizes the difference between the student and half-width MobileNetV1 on ADE20K was −0.50 percentage points. The paired 95% bootstrap interval was −1.41 to +0.42. It covers variation across test images for the fitted classifiers.

Run `python scores.py` to reproduce the scores from [per-image confusion matrices](../Results/Probes/). The [feature replay](../Results/feature-check5.json) matched all 50,778,112 student feature bytes across the two tests. [Complete results](../Results/transfer5.json)

## Tasks in the decoder

| Task | Check | Result |
| --- | --- | --- |
| Eight-class segmentation | [Stanford Background](../Results/scene-paired.json), 142 images | 70.97% mIoU |
| Eight-class segmentation | [ADE20K outdoors](../Results/adehold5-paired.json), 870 images | 64.00% mIoU |
| Outdoor relative depth | [KITTI](../Results/roads5-score6.json), 1,000 images | 84.05% pair ordering |
| Outdoor relative depth | [DIODE outdoors](../Results/diode-outdoor-score6.json), 446 images | 69.71% pair ordering |
| Binary tracking | [DAVIS](../Results/track6-validation.json), 30 clips, 1,969 masks | 66.69% mean IoU |

The compiled segmentation head reads both frozen features and original RGB tiles. Its scores are listed under `detail-region5` in the records. The outdoor depth check samples 4,096 pixel pairs per image and scores valid pairs with more than a 10% sensor depth difference. A tie earns half credit. The hummingbird uses a separate close-up head and a five-frame filter. Its color scale is relative to the clip. Thin wings and bills can disappear.

Tracking merges annotated instances into one foreground, excludes the labeled first frame and weights each clip equally. This measures mask IoU. It differs from the official DAVIS J&F metric. Strong occlusion and fast motion still cause drift. The public tracker includes four weight readouts for inspection. [160-frame replay](../Results/public-track160.json) · [132-frame close-up replay](../Results/bird8.json)

## Timing

Run `python benchmark.py --model Demo` after the [default build](../Compiler/README.md). The test rotates the same six photos through all six sample positions. Each mode has one warmup and six timed batches. I verified the output hashes outside the timed region.

| Output requested | Images/s on Apple M4 Pro |
| --- | ---: |
| Features | 9.91 |
| Scene labels | 7.73 |
| Outdoor relative depth | 5.33 |
| Features and all five photo heads | 4.28 |

These are separate passes with early exit. Later heads include the cost of decoding earlier pictures. The measurements include packing in-memory inputs, writing the MP4, invoking FFmpeg 8.0 with eight threads and extracting results. They exclude source file reads, model compilation, loading the model, video editing and display. Tracking and temporal depth use separate programs. [Raw timings](../Results/performance.json)
