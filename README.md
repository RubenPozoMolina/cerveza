# cerveza

Image editing with [`black-forest-labs/FLUX.2-dev`](https://huggingface.co/black-forest-labs/FLUX.2-dev) using Hugging Face `diffusers`.

## Structure

- `src/flux_image_editor.py`: `FluxImageEditor` class.
- `scripts/afraid_monk.py`: example that transforms `input/origin/monk.jpeg` into `output/afraid_monk.jpeg`.
- `scripts/normalize_characters.py`: normalizes the characters in `input/origin` into `input/normalized`.
- `src/video_generator.py`: `VideoGenerator` class (video from a source image to a target image with Wan2.2).
- `scripts/monk_transition.py`: example that first creates a start and an end image (`output/monk_start.png`, `output/monk_end.png`) from `input/normalized/monk.png` with FLUX.2, then generates `output/monk_transition.mp4` between them.
- `scripts/generate_video.py`: renders every shot of `input/screenplay.json` into a clip.
- `src/ltx_video_generator.py`: `LtxVideoGenerator` class (same idea as `VideoGenerator`, with LTX-2 instead of Wan2.2).
- `scripts/ltx_test.py`: renders shots of the screenplay with LTX-2, reusing the frames in `output/clips/`, to compare them with Wan2.2. Every execution writes to its own numbered folder, `output/ltx/run_NNNN/`.
- `input/style.md`: the visual style guide (markdown) that feeds every prompt.
- `src/style_guide.py`: `StyleGuide` class, parses `input/style.md` into prompt fragments.
- `src/media.py`: `concat_videos()`, joins the clips with ffmpeg and muxes the audio track.
- `input/origin/`: original character images. `input/normalized/`: normalized characters.
- `input/screenplay.json`: the script of the film (scenes and shots).
- `requirements.txt`: Python dependencies.

## Requirements

- Python 3.10 or newer (tested with 3.12).
- An NVIDIA GPU with CUDA is recommended. It also works without a GPU, but it is extremely slow.
- Disk space: the model repository weighs about **178 GB** and is downloaded to `~/.cache/huggingface`.
- Enough memory (VRAM/RAM). The text encoder (~48 GB) is loaded only to encode the prompt and freed before the transformer (~64 GB) and VAE are loaded, so they are never in memory at the same time.

## Installation

On Debian/Ubuntu the system Python is "externally managed" (PEP 668), so `pip install` outside a virtual environment fails with `error: externally-managed-environment`. Always install into a virtual environment (you may need `sudo apt install python3-venv` first):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

Check that the prompt shows the venv is active (`which pip` must point to `.venv/bin/pip`).

Install PyTorch **and torchvision together**, from the same index and with the CUDA version that matches your machine (see <https://pytorch.org/get-started/locally/>), for example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

`torchvision` is required: without it, loading the FLUX.2 text processor fails with `ValueError: The component <class '...pixtral.processing_pixtral._LazyModule.__getattr__.<locals>.Placeholder'> ... cannot be loaded`.

`torch` and `torchvision` must be built for the same CUDA version. A plain `pip install torchvision` (or letting `pip install -r requirements.txt` pull it in) downloads the default PyPI build, which may target a different CUDA version than your `torch`. In that case importing `transformers` or `diffusers` fails with `RuntimeError: Detected that PyTorch and torchvision were compiled with different CUDA major versions` followed by `Could not import module 'PreTrainedModel'`. Check the versions with `pip list | grep -E "^(torch|torchvision) "` (both must end with the same suffix, e.g. `+cu128`) and fix it by reinstalling torchvision from the index that matches your `torch`:

```bash
pip install --force-reinstall --no-deps torchvision --index-url https://download.pytorch.org/whl/cu128
```

If a CUDA-enabled PyTorch is already installed system-wide, create the venv with access to the system packages instead and skip the PyTorch step, so it is not downloaded again:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Avoid `--break-system-packages`: it can break the operating system's Python.

## Model access (Hugging Face)

FLUX.2-dev is a *gated* model:

1. Create an account at <https://huggingface.co> and accept the license at <https://huggingface.co/black-forest-labs/FLUX.2-dev>.
2. Create an access token (read permission) at <https://huggingface.co/settings/tokens>.
3. Authenticate with one of these options:

   ```bash
   export HF_TOKEN=hf_xxxxxxxxxxxx
   # or
   huggingface-cli login
   ```

## Usage

Included example (turns `input/origin/monk.jpeg` into `output/afraid_monk.jpeg`):

```bash
python scripts/afraid_monk.py
```

Normalize the characters (reads `input/characters.json`, original images in `input/origin/`, results in `input/normalized/<name>.png`):

```bash
python scripts/normalize_characters.py            # all characters
python scripts/normalize_characters.py axel monk  # only some of them
```

Each normalized character is a full-body, front-facing, stylized 3D animated character (Pixar / DreamWorks style) on a plain dark background with green mist and floating green magical lights. The background is generated by the model (no cut-out), and the text encoder is loaded only once for the whole batch.

Usage from code:

```python
from src.flux_image_editor import FluxImageEditor

editor = FluxImageEditor()
editor.edit(
    image="input/origin/monk.jpeg",
    prompt="Change the monk's expression to one of intense fear.",
    output_path="output/afraid_monk.jpeg",
    seed=42,
)
```

`FluxImageEditor.edit_many(images, prompts, output_paths, ...)` edits several images with one prompt each, loading the text encoder only once.

Main parameters of `FluxImageEditor.edit`: `image` (path, PIL image, or a list of them), `prompt`, `output_path`, `num_inference_steps` (50), `guidance_scale` (4.0), `seed`, `max_side` (1024) and `size` (exact `(width, height)` of the output; it replaces the size derived from the reference image).

The first run downloads the model, which can take a long time.

## Video generation

`VideoGenerator` creates a video that starts at a source image and ends at a target image, using [`Wan-AI/Wan2.2-I2V-A14B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) (about 118 GB, not gated). As with the image editor, the text encoder is loaded only to encode the prompts and freed before the two transformers and the VAE are loaded.

```bash
python scripts/monk_transition.py
python scripts/monk_transition.py --frames 17 --steps 10 --output /tmp/test.mp4  # quick test
```

At the beginning, the script generates the start and end images from the normalized monk with `FluxImageEditor` (the monk at the edge of the forest, and the monk deep in the forest looking worried). Images that already exist are reused; pass `--regenerate` to create them again. The FLUX pipeline is freed before the video model is loaded.

Usage from code:

```python
from src.video_generator import VideoGenerator

generator = VideoGenerator()
generator.generate(
    first_image="input/normalized/monk.png",
    last_image="output/afraid_monk.jpeg",
    prompt="The monk walks into a dark misty forest and looks around nervously.",
    output_path="output/monk_transition.mp4",
    seed=42,
)
```

Main parameters of `VideoGenerator.generate`: `first_image`, `last_image`, `prompt`, `output_path`, `negative_prompt`, `num_frames` (81, adjusted to 4k + 1; about 5 s), `fps` (16), `num_inference_steps` (40), `guidance_scale` (3.5), `seed` and `max_area` (480x832 pixels). The frame size follows the aspect ratio of `first_image`, and the last image is resized to match.

The cost grows with the number of frames, so a full 81-frame video takes much longer than a quick 9-frame / 4-step test.

## Video from the screenplay

`input/screenplay.json` describes the whole film (scenes → shots, with camera, action, emotion
and duration). The scenes follow the lyrics of the song (`input/cerveza.txt`), and the durations of
all the shots add up to the length of `input/Cerveza.mp3` (about 197 s), so the final video fits the
audio. `scripts/generate_video.py` renders it with the same recipe that works well in
`scripts/monk_transition.py`: a start frame generated with FLUX.2 from the normalized character
sheet, an end frame produced by *editing that start frame* (so the character design never drifts
between shots), and the clip generated with Wan2.2 I2V between both frames.

```bash
# quick test of a single shot (9 frames, 4 steps)
python scripts/generate_video.py

# every shot of the screenplay
python scripts/generate_video.py --all-shots

# concatenate the clips into output/clips/screenplay_full.mp4, with input/Cerveza.mp3 as audio
python scripts/generate_video.py --all-shots --assemble
```

The script works in two phases: first it generates **all** the start and end frames of the selected
shots, and only then the clips. Add `--images-only` to stop after the images, review them in
`output/clips/`, fix what is wrong (edit the prompts, `end_pose`, or redo a shot with
`--shots 1.2 --skip-frames --regenerate --images-only`), and run the same command again without
`--images-only`: the approved images are reused and only the videos are rendered.

```bash
python scripts/generate_video.py --all-shots --images-only      # 1. all images
python scripts/generate_video.py --all-shots --steps 40 --assemble  # 2. videos + final film
```

Without arguments it renders one test shot (`DEFAULT_TEST_SHOTS` in the script), so you can
validate the look before committing to the whole film. Artifacts land in `output/clips/`:
`scene<id>_shot<id>_start.png`, `..._end.png` and `...mp4`. Frames and clips that already exist
are reused; use `--regenerate` / `--regenerate-clips` to redo them, and `--skip-frames` to render
only the videos from frames you already approved. The number of frames per shot is derived from its
`duration_seconds` unless you pass `--frames`.

The style, the color palette, the lighting and the camera language are **not in the code**: they
live in the markdown style guide `input/style.md`, whose `##` sections (`base style`,
`negative`, `color palette`, `lighting`, `camera`) are injected into every prompt. Edit that file
to change the look of the whole film and regenerate. The character descriptions still come from
`input/characters.json`, so the film stays consistent with the normalized characters. Scenery is
described per scene in the screenplay.

Consistency between the start and end frame of every shot is enforced structurally: the end frame
is generated by *editing the start frame* (never from scratch), so the character keeps the same
design and only its pose, expression and the camera framing change.

The `location` of a scene accepts three optional fields. `empty_scene` is the affirmative description
of the place used by establishing shots (shots with no characters; it must never name a person, because
FLUX draws whatever you name). `ambient_motion` is the subtle motion of the place for the video prompt
(fog, flames, lights). `image` is a reference picture of the place, for example `input/tavern.jpeg` for
the Troll Tavern of scene 2. A shot only uses that picture when it sets `"location_reference": true`;
it is then passed to FLUX after the character sheets, so the building keeps its design. A character
that appears in several scenes is declared in each scene (repeat its `appearance`). To generate the
tavern scene: `python scripts/generate_video.py --shots 2.1 2.2 2.3 2.4 --images-only`.

Every character of a scene can have an `appearance` field in the screenplay: a fixed description
(gender, face, outfit and its colors) that is added to the start frame, end frame and video prompts
of every shot where the character appears. Without it the models only see a small figure in a wide
shot and invent the rest (the monk once came out as a woman in a green robe). The style guide also
states that the green of the scene belongs only to the fog and the lights, so it does not recolor
clothes. To redo a shot after changing it:
`python scripts/generate_video.py --shots 1.5 --regenerate --regenerate-clips --steps 40`.

The pose of the end frame is described per shot by the optional `end_pose` field of the
screenplay (a concrete description of arms, hands, posture and head direction). An editing model
copies the input image unless it is told exactly what the new pose looks like, so write one for
every shot with a character. The end frame also uses `--seed + 1`, because the same seed as the
start frame tends to reproduce its pose. To redo only the end frame of a shot after editing its
`end_pose`:

```bash
python scripts/generate_video.py --shots 1.2 --skip-frames --regenerate --regenerate-clips
```

If the clip looks blurry or ghosted in the middle (the character fades in and out), the video
model is cross-fading two frames that are too different. Keep the end frame at the same camera
angle, character position and background as the start frame, and change only the pose. The
prompts already ask for sharp images without motion blur, and the video prompt describes the
movement from the start pose to `end_pose`. Rebuild the frames and the clip with `--regenerate
--regenerate-clips`, and use full quality (`--steps 40`, no `--frames 9`) to judge sharpness:
the quick test mode (4 steps) is always blurry.

All start and end frames are generated at 1080x1350 px (4:5 portrait) by default, whether or not the
shot has a character, so every clip has the same format and the clips can be concatenated. Change it
with `--width` and `--height`. FLUX needs multiples of 16, so it renders at 1088x1360 (exactly 4:5)
and the frame is resized to the requested size. Wan2.2 copies the aspect ratio of the start frame and
limits the area with `--max-area` (832x480 by default), so the clips come out at about 560x704.
After changing the size, regenerate the frames and the clips with `--regenerate --regenerate-clips`.

If the face or the hands of a character look blurry in a clip, the cause is almost always the size
of the character in the frame: in a wide shot the face has only a few dozen pixels at Wan2.2's
resolution, and a fast turn or an orbiting camera smears it further. Frame the shot closer in the
screenplay (a medium shot or a close-up, as shot 1.5 does), keep the motion gentle, and raise the
video resolution with `--max-area` (for example `--max-area 921600`, about 720p, which needs more
memory). The video prompt and the Wan negative prompt already ask for a sharp face and sharp hands.
To redo a shot: `python scripts/generate_video.py --shots 1.5 --regenerate --regenerate-clips --steps 40`.
The test mode (9 frames, 4 steps) always looks blurry.

Nobody speaks in the clips (the film is set to a song that is added afterwards). A start or end frame
with a slightly open mouth makes Wan2.2 move the lips as if the character were talking, which makes no
sense for a character who is alone (it happened to the monk in shot 1.2). The video prompt therefore
ends with `SILENCE_HINT` (`scripts/generate_video.py`), which asks for a closed mouth and for
expression through the eyes, the eyebrows, the head, the hands and the body, and
`DEFAULT_NEGATIVE_PROMPT` (`src/video_generator.py`) rejects talking, singing and moving lips. To
render a clip again with these prompts, reusing its frames, run the script of your choice from
`local-scripts/` (that folder is ignored by git), for example one that calls
`python scripts/generate_video.py --shots 1.2 --skip-frames --regenerate-clips --steps 40`; try
another `--seed` if the mouth still moves.

`src/media.py` holds `concat_videos()`, which joins the clips with ffmpeg (bundled with
`imageio-ffmpeg`, no system install needed) and muxes the audio track when one is given.

## Trying LTX-2 instead of Wan2.2

If the motion of the Wan2.2 clips does not look natural, `LtxVideoGenerator` renders the same
shots with [LTX-2](https://huggingface.co/Lightricks/LTX-2) (19B, distilled checkpoint
[`rootonchair/LTX-2-19b-distilled`](https://huggingface.co/rootonchair/LTX-2-19b-distilled), in
`diffusers` format). Like Wan2.2 it receives a first and a last frame and a text prompt, so the
frames you already approved in `output/clips/` are reused and **only the video model changes**.
The Wan2.2 clips are never touched: the LTX-2 clips go to `output/ltx/`.

Every execution of the script creates a new numbered folder, `output/ltx/run_0001/`, `output/ltx/run_0002/`, and so on, and saves all its clips there. The folder with the highest number holds the latest output, and earlier runs are never overwritten. The script prints the folder it uses.

```bash
python scripts/ltx_test.py                    # shot 1.1 (an establishing shot, no character)
python scripts/ltx_test.py --shots 1.5        # a shot with a character
python scripts/ltx_test.py --shots 1.5 --seed 123    # a new run folder, the previous ones stay
python scripts/ltx_test.py --no-upscale       # quick run: half resolution, no refinement stage
```

The frames `scene<id>_shot<id>_start.png` and `..._end.png` must already exist (create them with
`python scripts/generate_video.py --shots 1.5 --images-only`). The script prints the prompt, the
time and how far the first and last video frames are from your images (0-255, lower is closer).

Requirements and costs:

- Disk: the model repository weighs about **87 GB** (transformer 36 GB, Gemma 3 text encoder 46 GB).
- Extra dependency: `av` (in `requirements.txt`). LTX-2 was tested with `diffusers` 0.43.0, `transformers` 5.27.1 and `av` 19.1.0; older `diffusers` versions may not include `LTX2ConditionPipeline`.
- As with the other models, the text encoder is loaded only to encode the prompt and freed before the transformer is loaded.
- Output: 24 fps and 1024x1280 for a 4:5 frame (two stages: 8 steps at half resolution, a 2x latent upsampler, then 3 refinement steps). Wan2.2 gives 16 fps and about 560x704.
- The distilled checkpoint has no negative prompt and no guidance: the prompt only says what you want. The `negative` section of the style guide is therefore not used; the other sections of `input/style.md` are. `--no-style` leaves the style guide out of the prompt (in a single test with seed 42 on shot 1.1 it did not help).
- The number of frames is always of the form 8k + 1; it is derived from `duration_seconds` unless you pass `--frames`.

What we saw when comparing both models (a single test, so judge it by eye):

- Shot 1.5 (the monk): LTX-2 spreads the action over the whole shot (he looks down, turns and looks up), while Wan2.2 keeps him almost still during the first half and makes the whole change of pose in the second half.
- The result depends on the seed. In shot 1.1 seeds 42 and 7 darkened or burned out the image halfway through the clip, and seed 123 stayed stable. Try several seeds with `--seed` and keep the best clip.
- The last half second is not smooth: the clip approaches the end image and then jumps to it (with one defective frame just before), and stays still until the end. In shot 1.5 this happens around frames 106-108 of 121. If the start and end images differ in color or lighting (for example the green glow on the ground and on the robe in the start frame of shot 1.5), the jump is more visible. Keep both images as close as possible in color and background, or cut the last half second when assembling the film.
- In shot 1.5 the robe looks green during most of the clip, because the start frame has the green glow on it; Wan2.2 darkens it gradually.

Usage from code:

```python
from src.ltx_video_generator import LtxVideoGenerator

generator = LtxVideoGenerator()
generator.generate(
    first_image="output/clips/scene1_shot5_start.png",
    last_image="output/clips/scene1_shot5_end.png",
    prompt="The monk turns slowly in place and looks up at the sky.",
    output_path="output/ltx/scene1_shot5.mp4",
    num_frames=121,
    seed=123,
)
```
