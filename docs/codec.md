# What runs inside the decoder?

Every decoded picture is an array of unsigned bytes. A motion vector fetches a translated block of bytes from a reference picture. Explicit weighted biprediction combines two such blocks. With a scale `s` that is a power of two, the compiler uses the following arithmetic per sample.

~~~text
v = floor((a*x + b*y + floor(s/2)) / s) + bias
out = min(255, max(0, v))
~~~

The [writer](../Compiler/avc.py) splits the bias over both prediction lists, adapts the shift for the implicit factor of two, and disables deblocking. For example, setting the two coefficients to 1 and −1 at unit scale gives `max(0, x-y)` for bytes. Chaining weighted prediction and clipping builds reductions, nonlinearities and local comparisons. Rounding and clipping happen at every step.

## A picture as memory

The coded surface is 2,048 × 512. Each spatial tile is 128 × 64 luma samples with a 64 × 32 grid in each of six positions. Removing the border leaves a 56 × 28 feature grid. Some reductions use long horizontal strips so that adjacent blocks can share prediction tables. [The allocator](../Compiler/native.py) recycles reference pictures as soon as their values expire.

The input writer splits a 224 × 112 RGB image into 48 tiles, one per channel and position in a 4 × 4 patch. H.264 intra PCM carries these bytes. The photo program takes four independent images in the four luma positions and two more in the chroma planes. Whole-cell shifts preserve the six positions throughout the network. The output reader undoes the permutation without a color conversion.

## Following a subject

The tracker computes four frames of features in parallel. The first annotation supplies positive and negative examples. A 32-weight classifier starts at zero. Each of four hinge-loss steps computes a margin, finds training examples that need an update, pools signed feature contributions, and updates the weights with saturating integer arithmetic. A weight occupies an encoded block and uses an offset of 15 to represent signed values.

The [four readouts](../Results/public-track160.json) appear at zero-based picture indices 3,884, 4,142, 4,400 and 4,658. FFmpeg outputs a 448 × 224 crop. One pixel from each 16 × 16 block in the top-left 8 × 4 grid gives the weights. No fitted target weights are fed back from Python.

For later frames the decoder combines the classifier response, 31 candidate positions from the prior frame, a small recurrent model and boundary refinement. The annotation, previous mask and weights persist in reference pictures as needed. Only the classifier is fitted on the first frame. The backbone and other learned components were trained offline.

The first four input frames need 7,150 coded pictures. Each additional group of four uses 6,469. The full example therefore takes `7,150 + 39 × 6,469 = 259,441` coded pictures. MP4 chunk offsets let the same H.264 instructions be reused across groups.

## Keeping depth steady

[The temporal program](../Compiler/video.py) partitions the clip into six contiguous strips with two extra frames on each end. It retains four past maps alongside the current RGB tiles in reference memory. The five-frame window is centered, so this mode requires two future frames. A neighbor with a very different predicted depth contributes little or nothing. The filter is intended for close-ups and includes no external optical flow.

![Hummingbird clip and relative depth at six times](depth.png)

## The host boundary

Python loads and crops the input, prepares RGB and guide planes, packs annotations, writes the bitstream, starts FFmpeg and extracts specified bytes. It also draws plots, maps feature channels to display colors and composites cutouts for presentation. Standard FFmpeg performs the feature extraction, dense predictions, online classifier updates, matching and temporal depth arithmetic. The separate evaluation probes in [the transfer test](results.md) ran outside the decoder.
