# Building the model

For immediate inference use the [precompiled model](../README.md#run-inference-on-a-photo). Rebuilding is optional. Run commands from the repository root. Pick a new destination for each command. Python and NumPy compile a network into a self-contained H.264 track. The examples use stock FFmpeg for decoding. The raw computation files can flash rapidly. Inspect the saved tensors, static previews or selected output pictures.

~~~sh
python Compiler/build.py --out out/rebuilt
python extract.py out/rebuilt/Photos.mp4 --task all --out out/decoded
python run.py --model out/rebuilt --out out/custom --task scene --png --export photo.jpg
~~~

The full build verifies its SHA-256 digest against [the recorded program](../Results/verify-photo.json). The complete photo program has 13,020 coded pictures including its input. The runner uses `Photos.mp4` and the two sidecar indexes `Input.json` and `Photos.json`. After compilation, `run.py` and `extract.py` need only Python’s standard library, `ffmpeg` and `ffprobe`.

## Select heads

~~~sh
python Compiler/build.py --out out/backbone --heads
python Compiler/build.py --out out/exterior --heads scene outdoor
python run.py --model out/backbone --out out/tokens --frames 12 clip.mp4
python run.py --model out/exterior --out out/labels --png photo.jpg
~~~

An empty list after `--heads` builds only the backbone. Omit the option entirely for all five heads. The runner stops after the last requested output. For a custom build, keep the matching `Photos.json` beside `Photos.mp4` or pass its directory to `extract.py --model`.

| Task | Shape per input | Meaning |
| --- | --- | --- |
| `features` | 28 × 56 × 32 | Frozen feature bytes |
| `scene` | 112 × 224 | IDs 0–7 for sky, trees, road, grass, water, building, mountain and other |
| `outdoor`, `indoor`, `macro` | 112 × 224 | Relative depth for outdoor scenes, rooms and close-ups. Larger values mean closer |
| `sal` | 112 × 224 | Foreground response |

`run.py` saves unsigned byte arrays with an initial batch dimension. The optional PNGs preserve the raw byte values. An eight-class label image looks nearly black until you assign a palette. See [preview.py](../preview.py) for a display example. Each batch has six slots. Short batches repeat their last input, and the runner trims padding from the returned arrays.

## Tracking and temporally filtered depth

~~~sh
python track.py clip.mp4 first-frame-mask.png --frames 12 --out out/wolf
python extract.py out/wolf/Track.mp4 --task weights --out out/readback
python Compiler/video.py clip.mp4 --model Demo --fps 10 --count 24 --out out/video
python extract.py out/video/Video.mp4 --task steady --out out/depth
~~~

The tracking program learns from a binary mask on frame one. Use a white subject on black. Both the mask and the video are center-cropped to 2:1. Choose a multiple of four frames. The output contains four signed 32-element vectors and 448 × 224 binary masks starting with frame two.

The temporal program requires the default full build. It applies a five-frame filter to the close-up head. Extract `macro` for the unfiltered output and `steady` for the filtered result. Keep `Video.json` beside the MP4 so the extractor can drop padding for nonmultiples of six.

## Source files

* [build.py](build.py) links the integer graph in `backbone.npz` to `sal.npz` and the four heads in [selected.json](../Results/selected.json).
* [circuit.py](circuit.py), [native.py](native.py) and [atlas.py](atlas.py) define tensor operations, allocate reference pictures and place the intermediate arrays.
* [avc.py](avc.py) writes the H.264 data, [packing.py](packing.py) places the RGB inputs and [container_mp4.py](container_mp4.py) writes the sample tables.
* [tracker.py](tracker.py) compiles the first-frame classifier, recurrent tracker and edge refinement. [video.py](video.py) compiles the depth filter.

The release starts with quantized weights and graphs. Offline training, the original teacher and the training datasets are outside its scope.

[Decoder layout](../docs/codec.md) · [Model terms](../DINO-LICENSE.md) · [Credits](../CREDITS.md)
