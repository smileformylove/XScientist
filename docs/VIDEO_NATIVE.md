# Local X-CLIP video encoder

Use a clip encoder to ask how a **sequence of observations** relates to
a short action description. Keep a separate track or time reference for
checking direction, start and end. Adjacent clips can overlap, so treating
their votes as independent trials can overstate confidence.

## Prepare one local checkpoint

Install the `video-deep` extra. Obtain these four regular files from the
[pinned Microsoft X-CLIP snapshot](https://huggingface.co/microsoft/xclip-base-patch32/tree/a2e27a78a2b5d802e894b8a1ef14f3a8ce490963)
and save them together outside the research repository.

- `config.json`
- `preprocessor_config.json`
- `tokenizer.json`
- `model.safetensors` (786,414,772 bytes)

Use the original bytes. The loader verifies lengths and SHA-256 before
parsing each file and rejects symlinks, hard links and modified files.
It constructs fixed Transformers classes, uses CPU inference, and never
downloads model files or loads repository code or pickle checkpoints.

## Encode a window

```python
from math import fsum
from xscientist.video_native import LocalVideoEncoder

encoder = LocalVideoEncoder("/models/xclip-base-patch32")
prompt = encoder.encode_text("a person entering a vehicle")

def similarity(frames):
    clip = encoder.encode_clip(frames)
    return fsum(a * b for a, b in zip(clip, prompt, strict=True))
```

Pass 2–16 time-ordered PIL RGB images from one stream and region. Resolve
any gaps, duplicate timestamps or conflicting evidence before calling the
encoder. Each image must be at most 4,096 pixels on its longest side and
fit the resize budget. Preserve the ordered source frame references when
saving results. The encoder sees sample order, without elapsed time.

The [model card](https://huggingface.co/microsoft/xclip-base-patch32)
describes training on Kinetics-400 with eight 224×224 frames. The adapter
maps the supplied frames to eight evenly spaced sample positions by rounding
to the nearest input index, including both endpoints. Fewer than eight
samples repeat observations. Longer windows may omit brief actions.
The visual tower jointly processes the eight positions and a multiframe
integration transformer pools their projections. The separate text tower
takes at most 512 characters and 77 tokens including both delimiters.
It produces a reusable prompt embedding without video-conditioned prompt
tuning. A cosine score between these two unit vectors can differ from
X-CLIP's full classifier score.

Keep `vector_space`, `dimensions`, `model_hash` and `preprocessing_hash`
together when comparing vectors. A 512-dimensional image embedding from a
different encoder is incompatible. Reversing a real clip may yield nearly
identical scores. Calibrate against reverse, missing-step and static
controls before using a cutoff. Check source frames around any proposed
transition.
