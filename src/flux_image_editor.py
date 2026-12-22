import gc
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, Flux2Pipeline, Flux2Transformer2DModel
from PIL import Image
from transformers import Mistral3ForConditionalGeneration


class FluxImageEditor:
    """Edit images with black-forest-labs/FLUX.2-dev through Hugging Face.

    The model is gated: you must accept the license at
    https://huggingface.co/black-forest-labs/FLUX.2-dev and authenticate with
    `huggingface-cli login` or the HF_TOKEN environment variable.

    To keep peak memory low (important on machines with unified CPU/GPU memory),
    the model is used in two stages: the text encoder is loaded only to encode
    the prompt and is freed afterwards; then the transformer and VAE are loaded
    to generate the image. Weights are loaded directly onto the target device.
    """

    MODEL_ID = "black-forest-labs/FLUX.2-dev"
    MULTIPLE = 16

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
        self._pipeline: Flux2Pipeline | None = None

    @property
    def pipeline(self) -> Flux2Pipeline:
        """Lazily load the transformer + VAE pipeline (without the text encoder)."""
        if self._pipeline is None:
            transformer = Flux2Transformer2DModel.from_pretrained(
                self.model_id,
                subfolder="transformer",
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                token=self.token,
            )
            vae = AutoencoderKLFlux2.from_pretrained(
                self.model_id,
                subfolder="vae",
                torch_dtype=self.torch_dtype,
                device_map=self.device,
                token=self.token,
            )
            self._pipeline = Flux2Pipeline.from_pretrained(
                self.model_id,
                transformer=transformer,
                vae=vae,
                text_encoder=None,
                tokenizer=None,
                torch_dtype=self.torch_dtype,
                token=self.token,
            )
        return self._pipeline

    def encode_prompt(self, prompt: str | list[str]) -> torch.Tensor:
        """Encode one or more prompts with the text encoder, which is freed before returning.

        Returns a tensor of shape (len(prompts), sequence_length, hidden_size) on the CPU.
        """
        text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
            self.model_id,
            subfolder="text_encoder",
            dtype=self.torch_dtype,
            device_map=self.device,
            token=self.token,
        )
        text_pipeline = Flux2Pipeline.from_pretrained(
            self.model_id,
            transformer=None,
            vae=None,
            text_encoder=text_encoder,
            torch_dtype=self.torch_dtype,
            token=self.token,
        )
        with torch.no_grad():
            prompt_embeds, _ = text_pipeline.encode_prompt(prompt=prompt, device=self.device)
        prompt_embeds = prompt_embeds.cpu()
        del text_pipeline, text_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return prompt_embeds

    def edit(
        self,
        image: str | Path | Image.Image | list[str | Path | Image.Image] | None,
        prompt: str,
        output_path: str | Path | None = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        seed: int | None = None,
        max_side: int = 1024,
        size: tuple[int, int] | None = None,
    ) -> Image.Image:
        """Edit one or more reference images according to the prompt.

        Args:
            image: path, PIL image, or a list of them (reference images); None generates
                the image from the prompt alone, with no image reference.
            prompt: description of the transformation to apply.
            output_path: if given, the result is saved to this path.
            num_inference_steps: number of denoising steps.
            guidance_scale: strength of the prompt guidance.
            seed: seed for reproducible results.
            max_side: maximum side length (px) of the output image.
            size: exact (width, height) of the saved image, e.g. (1080, 1350). When given it
                replaces the size derived from the reference image and `max_side`. The model
                needs multiples of 16, so it renders at the next multiple and the result is
                resized to exactly `size`.
        """
        prompt_embeds = self.encode_prompt(prompt)
        return self._generate(
            image,
            prompt_embeds,
            output_path,
            num_inference_steps,
            guidance_scale,
            seed,
            max_side,
            size,
        )

    def edit_many(
        self,
        images: list[str | Path | Image.Image | list[str | Path | Image.Image]],
        prompts: list[str],
        output_paths: list[str | Path | None] | None = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        seed: int | None = None,
        max_side: int = 1024,
        size: tuple[int, int] | None = None,
    ) -> list[Image.Image]:
        """Edit several images, each with its own prompt, loading the text encoder only once.

        Args:
            images: one entry per job (a path, PIL image, or list of reference images).
            prompts: one prompt per job.
            output_paths: optional output path per job.
            The remaining arguments are the same as in `edit` and apply to every job.
        """
        if len(images) != len(prompts):
            raise ValueError("`images` and `prompts` must have the same length")
        if output_paths is None:
            output_paths = [None] * len(images)
        if len(output_paths) != len(images):
            raise ValueError("`output_paths` must have the same length as `images`")

        all_embeds = self.encode_prompt(prompts)
        results = []
        for index, (image, output_path) in enumerate(zip(images, output_paths)):
            results.append(
                self._generate(
                    image,
                    all_embeds[index : index + 1],
                    output_path,
                    num_inference_steps,
                    guidance_scale,
                    seed,
                    max_side,
                    size,
                )
            )
        return results

    def _generate(
        self,
        image: str | Path | Image.Image | list[str | Path | Image.Image] | None,
        prompt_embeds: torch.Tensor,
        output_path: str | Path | None,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int | None,
        max_side: int,
        size: tuple[int, int] | None = None,
    ) -> Image.Image:
        images = [] if image is None else [self._load_image(i) for i in (image if isinstance(image, list) else [image])]
        if size is not None:
            width, height = self._round_up(size[0]), self._round_up(size[1])
        elif images:
            width, height = self._output_size(images[0], max_side)
        else:
            # No reference image: square default, matching the model's native resolution.
            width = height = 1024

        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)

        pipe_kwargs = {}
        if images:
            pipe_kwargs["image"] = images
        result = self.pipeline(
            **pipe_kwargs,
            prompt_embeds=prompt_embeds.to(self.device),
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

        if size is not None and result.size != tuple(size):
            result = result.resize(tuple(size), Image.LANCZOS)

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.save(output_path)
        return result

    def unload(self) -> None:
        """Free the transformer and VAE so other models can use the memory."""
        self._pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _load_image(image: str | Path | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @classmethod
    def _round_up(cls, value: int) -> int:
        """Round a side length up to the next multiple of 16 (required by the model)."""
        return -(-value // cls.MULTIPLE) * cls.MULTIPLE

    @classmethod
    def _output_size(cls, image: Image.Image, max_side: int) -> tuple[int, int]:
        """Keep the aspect ratio, cap the longest side and round to multiples of 16."""
        scale = min(1.0, max_side / max(image.size))
        width = max(cls.MULTIPLE, round(image.width * scale / cls.MULTIPLE) * cls.MULTIPLE)
        height = max(cls.MULTIPLE, round(image.height * scale / cls.MULTIPLE) * cls.MULTIPLE)
        return width, height
