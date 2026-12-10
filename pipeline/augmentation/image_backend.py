"""Diffusers implementations; model initialization and inference stay isolated."""
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .configuration import GenerationConfig
from .records import GenerationJob
from .references import prepare_reference


@dataclass
class RenderResult:
    image: Any
    references: list[Any]
    peak_memory_gib: float


class DiffusersBackend:
    def __init__(self, config: GenerationConfig):
        import torch
        self.config, self.torch = config, torch
        start = time.perf_counter()
        self.pipe = self._load_pipeline()
        self.runtime = dict(
            backend=config.backend,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        self._place_pipeline()
        torch.cuda.synchronize()
        self.runtime['model_load_seconds'] = time.perf_counter() - start
        self.pipe.vae.enable_tiling()
        self.pipe.set_progress_bar_config(disable=False)

    def _load_pipeline(self):
        config, torch = self.config, self.torch
        options = dict(local_files_only=Path(config.model_path).is_dir())
        if config.backend == 'sdxl':
            from diffusers import StableDiffusionXLPipeline
            return StableDiffusionXLPipeline.from_pretrained(
                config.model_path, torch_dtype=torch.float16,
                variant='fp16', **options)
        if config.backend == 'flux-klein':
            from diffusers import Flux2KleinPipeline
            kind = Flux2KleinPipeline
        elif config.backend == 'flux-kontext':
            from diffusers import FluxKontextPipeline
            kind = FluxKontextPipeline
        else:
            raise ValueError(f'Unknown backend: {config.backend}')
        return kind.from_pretrained(
            config.model_path, torch_dtype=torch.bfloat16, **options)

    def _place_pipeline(self):
        torch, config = self.torch, self.config
        if config.backend in ('flux-klein', 'sdxl'):
            self.pipe.to('cuda:0')
            residency = {
                name: sorted({str(param.device) for param in module.parameters()})
                for name, module in self.pipe.components.items()
                if isinstance(module, torch.nn.Module)}
            assert all(devices == ['cuda:0'] for devices in residency.values()), residency
            self.runtime.update(cpu_offload=False, component_devices=residency)
            return
        from accelerate import cpu_offload
        transformer = self.pipe.transformer
        self.runtime.update(
            transformer_blocks=len(transformer.transformer_blocks)
            + len(transformer.single_transformer_blocks),
            blocks_per_group=config.kontext_blocks_per_group,
            use_stream=False, cpu_offload=True)
        transformer.enable_group_offload(
            onload_device=torch.device('cuda:0'), offload_device=torch.device('cpu'),
            offload_type='block_level',
            num_blocks_per_group=config.kontext_blocks_per_group, use_stream=False)
        self.pipe.text_encoder.to('cuda:0')
        cpu_offload(self.pipe.text_encoder_2, execution_device=torch.device('cuda:0'))
        self.pipe.vae.to('cuda:0')

    def _reference_inputs(self, job):
        config = self.config
        if config.backend == 'sdxl':
            return [], {}
        references = [
            prepare_reference(path, config.size, self.pipe.vae_scale_factor * 2)
            for path in job.image_paths]
        inputs = dict(image=references if config.two_references else references[0])
        if config.backend != 'flux-klein':
            inputs.update(max_area=config.size**2, _auto_resize=config.size >= 1024)
        return references, inputs

    def render(self, job: GenerationJob):
        config, torch = self.config, self.torch
        torch.cuda.reset_peak_memory_stats()
        references, inputs = self._reference_inputs(job)
        result = self.pipe(
            prompt=job.prompt, width=config.size, height=config.size,
            num_inference_steps=config.steps, guidance_scale=config.guidance,
            generator=torch.Generator('cpu').manual_seed(
                job.record.sample.generation_seed), **inputs).images[0]
        return RenderResult(
            result, references, torch.cuda.max_memory_allocated() / 1024**3)

    def close(self):
        import gc
        del self.pipe
        gc.collect()
        self.torch.cuda.empty_cache()
