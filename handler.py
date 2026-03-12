"""
RunPod Serverless Worker — Qwen-Image-2512
El modelo se carga UNA SOLA VEZ al iniciar el worker.
Cada job recibe { prompt, width, height, steps, guidance_scale, negative_prompt }
y devuelve la imagen en base64.
"""

import runpod
import torch
import base64
import io
import os
import math
import logging

from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────
MODEL_ID      = "Qwen/Qwen-Image-2512"
LORA_ID       = "lightx2v/Qwen-Image-2512-Lightning"
USE_LIGHTNING = os.getenv("USE_LIGHTNING", "true").lower() == "true"
HF_TOKEN      = os.getenv("HF_TOKEN", None)

# ─────────────────────────────────────────────────────────────
# CARGA DEL MODELO (una sola vez al arrancar el container)
# ─────────────────────────────────────────────────────────────
logger.info(f"Cargando modelo {MODEL_ID}  |  Lightning={USE_LIGHTNING}")

if USE_LIGHTNING:
    scheduler_config = {
        "base_image_seq_len": 256,
        "base_shift": math.log(3),
        "invert_sigmas": False,
        "max_image_seq_len": 8192,
        "max_shift": math.log(3),
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": None,
        "stochastic_sampling": False,
        "time_shift_type": "exponential",
        "use_beta_sigmas": False,
        "use_dynamic_shifting": True,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    }
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        scheduler=scheduler,
        torch_dtype=torch.bfloat16,
        token=HF_TOKEN,
    ).to("cuda")
    pipe.load_lora_weights(LORA_ID)
    DEFAULT_STEPS = 4
else:
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        token=HF_TOKEN,
    ).to("cuda")
    DEFAULT_STEPS = 50

logger.info("Modelo listo ✓")


# ─────────────────────────────────────────────────────────────
# HANDLER — se ejecuta por cada job
# ─────────────────────────────────────────────────────────────
def handler(job):
    job_input = job.get("input", {})

    prompt          = job_input.get("prompt", "")
    negative_prompt = job_input.get("negative_prompt", "blurry, low quality, distorted, watermark")
    width           = int(job_input.get("width", 1024))
    height          = int(job_input.get("height", 1024))
    steps           = int(job_input.get("num_inference_steps", DEFAULT_STEPS))
    guidance_scale  = float(job_input.get("guidance_scale", 5.0))
    seed            = job_input.get("seed", None)

    if not prompt:
        return {"error": "El campo 'prompt' es requerido"}

    logger.info(f"Generando | prompt: {prompt[:60]}... | {width}x{height} | steps={steps}")

    try:
        generator = torch.Generator("cuda").manual_seed(seed) if seed is not None else None

        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        logger.info("Imagen generada ✓")
        return {
            "image_base64": img_b64,
            "width": width,
            "height": height,
            "steps_used": steps,
        }

    except Exception as e:
        logger.error(f"Error: {e}")
        return {"error": str(e)}


runpod.serverless.start({"handler": handler})
