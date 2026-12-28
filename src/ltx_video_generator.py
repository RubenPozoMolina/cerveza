import gc
from pathlib import Path

import torch
from diffusers import (
    LTX2ConditionPipeline,
    LTX2LatentUpsamplePipeline,
    LTX2VideoTransformer3DModel,
)
from diffusers.models.latent_upscaler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.pipelines.ltx2.utils import (
    DISTILLED_SIGMA_VALUES,
    STAGE_2_DISTILLED_SIGMA_VALUES,
)
from diffusers.utils import export_to_video
from PIL import Image
from transformers import Gemma3ForConditionalGeneration

# The distilled checkpoint runs a single forward pass per step: every guidance term of the
# pipeline (classifier-free, spatio-temporal and modality isolation, for video and audio) must
# be switched off. The defaults of the pipeline signature enable them.
NO_GUIDANCE = {
    "guidance_scale": 1.0,
    "audio_guidance_scale": 1.0,
    "stg_scale": 0.0,
    "audio_stg_scale": 0.0,
    "modality_scale": 1.0,
    "audio_modality_scale": 1.0,
    "guidance_rescale": 0.0,
    "audio_guidance_rescale": 0.0,
}


class LtxVideoGenerator:
    """Generate a video that starts at a source image and ends at a target image.

    It uses LTX-2 (https://huggingface.co/Lightricks/LTX-2, distilled 19B checkpoint) through
    diffusers: the model receives the first and the last frame as conditions and generates the
    motion in between, guided by a text prompt. It is the counterpart of `VideoGenerator`
    (Wan2.2) with the same `generate()` arguments, so both can be compared on the same frames.

    Generation has two stages, as recommended for the distilled checkpoint: 8 denoising steps
    at half resolution, a 2x latent upsampler, and 3 refinement steps at full resolution.

    To keep peak memory low (important on machines with unified CPU/GPU memory), the text
    encoder (Gemma 3) is loaded only to encode the prompt and is freed afterwards; then the
    transformer, the text connectors and the VAEs are loaded to generate the video. Weights
    are loaded directly onto the target device.
    """

    MODEL_ID = "rootonchair/LTX-2-19b-distilled"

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
        self._pipeline: LTX2ConditionPipeline | None = None
        self._upsample_pipeline: LTX2LatentUpsamplePipeline | None = None

    @property
    def pipeline(self) -> LTX2ConditionPipeline:
        """Lazily load the transformer + connectors + VAEs pipeline (without the text encoder)."""
        if self._pipeline is None:
            transformer = LTX2VideoTransformer3DModel.from_pretrained(
                self.model_id,
                subfolder="transformer",
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                token=self.token,
            )
            pipeline = LTX2ConditionPipeline.from_pretrained(
                self.model_id,
                transformer=transformer,
                text_encoder=None,
                tokenizer=None,
                torch_dtype=self.torch_dtype,
                token=self.token,
            )
            pipeline.to(self.device)
            pipeline.vae.enable_tiling()
            self._pipeline = pipeline
        return self._pipeline

    @property
    def upsample_pipeline(self) -> LTX2LatentUpsamplePipeline:
        """Lazily load the 2x latent upsampler; it shares the VAE with the main pipeline."""
        if self._upsample_pipeline is None:
            latent_upsampler = LTX2LatentUpsamplerModel.from_pretrained(
                self.model_id,
                subfolder="latent_upsampler",
                torch_dtype=self.torch_dtype,
                token=self.token,
            )
            upsample_pipeline = LTX2LatentUpsamplePipeline(
                vae=self.pipeline.vae, latent_upsampler=latent_upsampler
            )
            upsample_pipeline.to(self.device)
            self._upsample_pipeline = upsample_pipeline
        return self._upsample_pipeline

    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the prompt with the text encoder, which is freed before returning."""
        text_encoder = Gemma3ForConditionalGeneration.from_pretrained(
            self.model_id,
            subfolder="text_encoder",
            dtype=self.torch_dtype,
            device_map=self.device,
            token=self.token,
        )
        text_pipeline = LTX2ConditionPipeline.from_pretrained(
            self.model_id,
            transformer=None,
            vae=None,
            audio_vae=None,
            connectors=None,
            vocoder=None,
            text_encoder=text_encoder,
            torch_dtype=self.torch_dtype,
            token=self.token,
        )
        with torch.no_grad():
            prompt_embeds, prompt_mask, _, _ = text_pipeline.encode_prompt(
                prompt=prompt,
                do_classifier_free_guidance=False,
                device=self.device,
            )
        prompt_embeds, prompt_mask = prompt_embeds.cpu(), prompt_mask.cpu()
        del text_pipeline, text_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return prompt_embeds, prompt_mask

    def generate(
        self,
        first_image: str | Path | Image.Image,
        last_image: str | Path | Image.Image,
        prompt: str,
        output_path: str | Path | None = None,
        num_frames: int = 97,
        fps: int = 24,
        seed: int | None = None,
        max_area: int = 512 * 640,
        upscale: bool = True,
        condition_stage_2: bool = True,
    ) -> list[Image.Image]:
        """Generate a video that goes from `first_image` to `last_image`.

        Args:
            first_image: path or PIL image used as the first frame.
            last_image: path or PIL image used as the last frame.
            prompt: description of the motion between both images. The distilled checkpoint
                has no negative prompt: describe what you want, never what you do not want.
            output_path: if given, the video is saved to this path (mp4, without audio).
            num_frames: number of frames; it is adjusted to the form 8k + 1 (97 = ~4 s at 24 fps).
            fps: frames per second of the generated and the saved video.
            seed: seed for reproducible results.
            max_area: maximum number of pixels per frame of the first (half resolution) stage;
                the aspect ratio of `first_image` is preserved. With `upscale` the final video
                is twice as wide and twice as high.
            upscale: run the 2x latent upsampler and the refinement stage.
            condition_stage_2: apply the first and last frame again, at full resolution, in the
                refinement stage, so the video starts and ends exactly at the given images.

        Returns:
            The list of generated frames.
        """
        first = self._load_image(first_image)
        last = self._load_image(last_image)
        width, height = self._output_size(first, max_area)
        num_frames = self._valid_num_frames(num_frames)

        prompt_embeds, prompt_mask = self.encode_prompt(prompt)
        prompt_embeds, prompt_mask = prompt_embeds.to(self.device), prompt_mask.to(self.device)

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        pipeline = self.pipeline
        result = pipeline(
            conditions=self._conditions(first, last, width, height),
            prompt_embeds=prompt_embeds,
            prompt_attention_mask=prompt_mask,
            width=width,
            height=height,
            num_frames=num_frames,
            frame_rate=float(fps),
            num_inference_steps=len(DISTILLED_SIGMA_VALUES),
            sigmas=DISTILLED_SIGMA_VALUES,
            generator=generator,
            output_type="latent" if upscale else "np",
            return_dict=False,
            **NO_GUIDANCE,
        )

        if upscale:
            video_latent, audio_latent = result
            upscaled_latent = self.upsample_pipeline(
                latents=video_latent, output_type="latent", return_dict=False
            )[0]
            conditions = None
            if condition_stage_2:
                conditions = self._conditions(first, last, width * 2, height * 2)
            result = pipeline(
                conditions=conditions,
                latents=upscaled_latent,
                audio_latents=audio_latent,
                prompt_embeds=prompt_embeds,
                prompt_attention_mask=prompt_mask,
                width=width * 2,
                height=height * 2,
                num_frames=num_frames,
                frame_rate=float(fps),
                num_inference_steps=len(STAGE_2_DISTILLED_SIGMA_VALUES),
                sigmas=STAGE_2_DISTILLED_SIGMA_VALUES,
                generator=generator,
                output_type="np",
                return_dict=False,
                **NO_GUIDANCE,
            )

        video, _audio = result
        frames = [Image.fromarray((frame * 255).round().clip(0, 255).astype("uint8")) for frame in video[0]]

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(output_path), fps=fps)
        return frames

    @staticmethod
    def _conditions(
        first: Image.Image, last: Image.Image, width: int, height: int
    ) -> list[LTX2VideoCondition]:
        """Condition the first and the last frame of the video on the given images."""
        return [
            LTX2VideoCondition(frames=first.resize((width, height), Image.LANCZOS), index=0, strength=1.0),
            LTX2VideoCondition(frames=last.resize((width, height), Image.LANCZOS), index=-1, strength=1.0),
        ]

    @staticmethod
    def _load_image(image: str | Path | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @staticmethod
    def _output_size(image: Image.Image, max_area: int, multiple: int = 32) -> tuple[int, int]:
        """Size of the first stage with the aspect ratio of `image`, at most `max_area` pixels,
        and sides that are multiples of `multiple` (required by the model)."""
        aspect = image.height / image.width
        height = round((max_area * aspect) ** 0.5) // multiple * multiple
        width = round((max_area / aspect) ** 0.5) // multiple * multiple
        return max(width, multiple), max(height, multiple)

    @staticmethod
    def _valid_num_frames(num_frames: int) -> int:
        """The model needs a number of frames of the form 8k + 1."""
        if num_frames < 9:
            raise ValueError("`num_frames` must be at least 9")
        return (num_frames - 1) // 8 * 8 + 1
