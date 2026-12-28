import gc
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
from diffusers.utils import export_to_video
from PIL import Image
from transformers import UMT5EncoderModel

DEFAULT_NEGATIVE_PROMPT = (
    "static, motionless, still image, blurry, low quality, worst quality, jpeg artifacts, "
    "blurry face, blurred hands, smeared face, smudged face, out of focus, motion blur, "
    "fused fingers, melted hands, "
    "talking, speaking, singing, shouting, yawning, open mouth, moving lips, lip movement, lip sync, "
    "ghosting, double exposure, transparent, translucent, cross-fade, dissolve, morphing, "
    "woman, female, feminine, girl, long hair, dress, green robe, "
    "pants, trousers, leggings, jeans, split legs, visible legs, "
    "deformed, distorted, disfigured, extra limbs, extra fingers, bad anatomy, "
    "cluttered background, text, watermark, subtitles"
)


class VideoGenerator:
    """Generate a video that starts at a source image and ends at a target image.

    It uses Wan2.2 I2V (https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) through
    diffusers: the model receives the first and the last frame and generates the motion in
    between, guided by a text prompt.

    To keep peak memory low (important on machines with unified CPU/GPU memory), the model
    is used in two stages: the text encoder is loaded only to encode the prompts and is
    freed afterwards; then the two denoising transformers and the VAE are loaded to
    generate the video. Weights are loaded directly onto the target device.
    """

    MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        token: str | None = None,
    ):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_dtype = torch_dtype
        self.token = token
        self._pipeline: WanImageToVideoPipeline | None = None

    @property
    def pipeline(self) -> WanImageToVideoPipeline:
        """Lazily load the transformers + VAE pipeline (without the text encoder)."""
        if self._pipeline is None:
            transformer = WanTransformer3DModel.from_pretrained(
                self.model_id,
                subfolder="transformer",
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                token=self.token,
            )
            transformer_2 = WanTransformer3DModel.from_pretrained(
                self.model_id,
                subfolder="transformer_2",
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                token=self.token,
            )
            vae = AutoencoderKLWan.from_pretrained(
                self.model_id,
                subfolder="vae",
                torch_dtype=torch.float32,
                device_map=self.device,
                token=self.token,
            )
            self._pipeline = WanImageToVideoPipeline.from_pretrained(
                self.model_id,
                transformer=transformer,
                transformer_2=transformer_2,
                vae=vae,
                text_encoder=None,
                tokenizer=None,
                torch_dtype=self.torch_dtype,
                token=self.token,
            )
        return self._pipeline

    def encode_prompt(
        self, prompt: str, negative_prompt: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the prompts with the text encoder, which is freed before returning."""
        text_encoder = UMT5EncoderModel.from_pretrained(
            self.model_id,
            subfolder="text_encoder",
            dtype=self.torch_dtype,
            device_map=self.device,
            token=self.token,
        )
        text_pipeline = WanImageToVideoPipeline.from_pretrained(
            self.model_id,
            transformer=None,
            transformer_2=None,
            vae=None,
            text_encoder=text_encoder,
            torch_dtype=self.torch_dtype,
            token=self.token,
        )
        with torch.no_grad():
            prompt_embeds, negative_embeds = text_pipeline.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=True,
                device=self.device,
            )
        prompt_embeds, negative_embeds = prompt_embeds.cpu(), negative_embeds.cpu()
        del text_pipeline, text_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return prompt_embeds, negative_embeds

    def generate(
        self,
        first_image: str | Path | Image.Image,
        last_image: str | Path | Image.Image,
        prompt: str,
        output_path: str | Path | None = None,
        negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
        num_frames: int = 81,
        fps: int = 16,
        num_inference_steps: int = 40,
        guidance_scale: float = 3.5,
        seed: int | None = None,
        max_area: int = 480 * 832,
    ) -> list[Image.Image]:
        """Generate a video that goes from `first_image` to `last_image`.

        Args:
            first_image: path or PIL image used as the first frame.
            last_image: path or PIL image used as the last frame.
            prompt: description of the motion/transition between both images.
            output_path: if given, the video is saved to this path (mp4).
            negative_prompt: what the model should avoid.
            num_frames: number of frames; it is adjusted to the form 4k + 1 (81 = ~5 s at 16 fps).
            fps: frames per second of the saved video.
            num_inference_steps: number of denoising steps.
            guidance_scale: strength of the prompt guidance (used by both transformers).
            seed: seed for reproducible results.
            max_area: maximum number of pixels per frame; the aspect ratio of `first_image`
                is preserved.

        Returns:
            The list of generated frames.
        """
        first = self._load_image(first_image)
        last = self._load_image(last_image)
        width, height = self._output_size(first, max_area)
        first = first.resize((width, height), Image.LANCZOS)
        last = last.resize((width, height), Image.LANCZOS)
        num_frames = self._valid_num_frames(num_frames)

        prompt_embeds, negative_embeds = self.encode_prompt(prompt, negative_prompt)

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        frames = self.pipeline(
            image=first,
            last_image=last,
            prompt_embeds=prompt_embeds.to(self.device),
            negative_prompt_embeds=negative_embeds.to(self.device),
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).frames[0]

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(output_path), fps=fps)
        return frames

    @staticmethod
    def _load_image(image: str | Path | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @staticmethod
    def _output_size(image: Image.Image, max_area: int, multiple: int = 16) -> tuple[int, int]:
        """Frame size with the aspect ratio of `image`, at most `max_area` pixels,
        and sides that are multiples of `multiple` (required by the model)."""
        aspect = image.height / image.width
        height = round((max_area * aspect) ** 0.5) // multiple * multiple
        width = round((max_area / aspect) ** 0.5) // multiple * multiple
        return max(width, multiple), max(height, multiple)

    @staticmethod
    def _valid_num_frames(num_frames: int) -> int:
        """The model needs a number of frames of the form 4k + 1."""
        if num_frames < 5:
            raise ValueError("`num_frames` must be at least 5")
        return (num_frames - 1) // 4 * 4 + 1
