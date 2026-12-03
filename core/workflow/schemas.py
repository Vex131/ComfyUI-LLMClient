"""Workflow inspection allowlists, limits and sanitized schema/value parsing."""
import itertools
import math
import re

MAX_NODES = 300
MAX_EDGES = 800
MAX_DEPTH = 20
MAX_RESULTS = 40
MAX_BYTES = 18000
SECTIONS = frozenset(("summary", "models", "prompting", "conditioning", "loras",
                      "generation", "topology", "node"))
SCOPES = frozenset(("related", "upstream", "downstream", "workflow"))
SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
SAFE_NAME = re.compile(r"^[A-Za-z0-9_ .+()/-]{1,200}$")
SAFE_CLASS = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
MODEL_KEYS = frozenset(("ckpt_name", "unet_name", "model_name", "clip_name",
                        "clip_name1", "clip_name2", "clip_name3", "vae_name",
                        "lora_name", "diffusion_model", "vae_name1"))
SETTING_KEYS = frozenset(("steps", "cfg", "sampler_name", "scheduler", "denoise",
                          "seed", "noise_seed", "add_noise", "start_at_step",
                          "end_at_step", "return_with_leftover_noise", "guidance",
                          "strength_model", "strength_clip", "stop_at_clip_layer"))
INTEGER_SETTINGS = frozenset(("steps", "seed", "noise_seed", "start_at_step",
                              "end_at_step", "stop_at_clip_layer"))
FLOAT_SETTINGS = frozenset(("cfg", "denoise", "guidance", "strength_model", "strength_clip"))
CHOICE_SETTINGS = {
    "add_noise": frozenset(("enable", "disable")),
    "return_with_leftover_noise": frozenset(("enable", "disable")),
    "scheduler": frozenset(("normal", "karras", "exponential", "sgm_uniform", "simple",
                            "ddim_uniform", "beta", "linear_quadratic", "kl_optimal")),
    "sampler_name": frozenset(("euler", "euler_ancestral", "heun", "heunpp2", "dpm_2",
                               "dpm_2_ancestral", "lms", "dpm_fast", "dpm_adaptive",
                               "dpmpp_2s_ancestral", "dpmpp_sde", "dpmpp_sde_gpu",
                               "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu",
                               "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "ddim", "uni_pc",
                               "uni_pc_bh2", "deis", "res_multistep", "res_multistep_ancestral",
                               "gradient_estimation", "er_sde", "seeds_2", "seeds_3")),
}
EDGE_KEYS = frozenset(("model", "clip", "vae", "positive", "negative", "conditioning",
                       "conditioning_to", "conditioning_from", "text", "text_input",
                       "guider", "sampler", "sigmas", "noise", "latent_image",
                       "samples", "image", "images", "pixels", "start_image", "end_image"))
FLOW_TYPES = frozenset(("STRING", "CONDITIONING"))
MODEL_TYPES = frozenset(("MODEL", "CLIP", "GUIDER"))
MODEL_NODES = {
    "CheckpointLoaderSimple": ("ckpt_name",),
    "CheckpointLoader": ("ckpt_name",),
    "UNETLoader": ("unet_name",),
    "DiffusionModelLoader": ("unet_name",),
    "CLIPLoader": ("clip_name",),
    "DualCLIPLoader": ("clip_name1", "clip_name2"),
    "TripleCLIPLoader": ("clip_name1", "clip_name2", "clip_name3"),
    "LoraLoader": ("lora_name",),
    "LoraLoaderModelOnly": ("lora_name",),
    # Adapter registry: add only node classes with known input semantics.
    "UnetLoaderGGUF": ("unet_name",),
    "UNETLoaderGGUF": ("unet_name",),
    "CLIPLoaderGGUF": ("clip_name",),
    "DualCLIPLoaderGGUF": ("clip_name1", "clip_name2"),
    "VAELoader": ("vae_name",),
}
KNOWN_OUTPUTS = {
    "LLMPatternExtract": ("STRING",) * 12,
    "CheckpointLoaderSimple": ("MODEL", "CLIP", "VAE"),
    "CheckpointLoader": ("MODEL", "CLIP", "VAE"),
    "UNETLoader": ("MODEL",), "DiffusionModelLoader": ("MODEL",),
    "UnetLoaderGGUF": ("MODEL",), "UNETLoaderGGUF": ("MODEL",),
    "CLIPLoader": ("CLIP",), "DualCLIPLoader": ("CLIP",),
    "TripleCLIPLoader": ("CLIP",), "CLIPLoaderGGUF": ("CLIP",),
    "DualCLIPLoaderGGUF": ("CLIP",), "VAELoader": ("VAE",),
    "LoraLoader": ("MODEL", "CLIP"), "LoraLoaderModelOnly": ("MODEL",),
    "CLIPTextEncode": ("CONDITIONING",), "CFGGuider": ("GUIDER",),
    "KSampler": ("LATENT",), "KSamplerAdvanced": ("LATENT",),
    "SamplerCustom": ("LATENT",), "SamplerCustomAdvanced": ("LATENT", "LATENT"),
    "EmptyLatentImage": ("LATENT",),
    "SVD_img2vid_Conditioning": ("CONDITIONING", "CONDITIONING", "LATENT"),
    "LTXVConditioning": ("CONDITIONING", "CONDITIONING"),
    "WanImageToVideo": ("CONDITIONING", "CONDITIONING", "LATENT"),
    "WanFirstLastFrameToVideo": ("CONDITIONING", "CONDITIONING", "LATENT"),
    "VAEEncode": ("LATENT",), "VAEEncodeForInpaint": ("LATENT",),
    "LoadImage": ("IMAGE", "MASK"),
}
INPUT_TYPES = {"model": "MODEL", "clip": "CLIP", "vae": "VAE", "guider": "GUIDER",
               "positive": "CONDITIONING", "negative": "CONDITIONING",
               "conditioning": "CONDITIONING", "conditioning_to": "CONDITIONING",
               "conditioning_from": "CONDITIONING", "text": "STRING", "text_input": "STRING",
               "latent_image": "LATENT", "samples": "LATENT", "image": "IMAGE", "images": "IMAGE",
               "pixels": "IMAGE", "start_image": "IMAGE", "end_image": "IMAGE"}
DIMENSION_KEYS = frozenset(("width", "height", "batch_size", "length", "num_frames", "frame_rate", "fps", "duration"))
DIMENSION_NODES = {
    "EmptyLatentImage": "image", "EmptySD3LatentImage": "image",
    "EmptyLatentVideo": "video", "EmptyHunyuanLatentVideo": "video",
    "EmptyMochiLatentVideo": "video", "EmptyLTXVLatentVideo": "video",
    "LTXVConditioning": "video", "SVD_img2vid_Conditioning": "video",
    "WanImageToVideo": "video", "WanFirstLastFrameToVideo": "video", "EmptyWanLatentVideo": "video",
}
SAMPLERS = frozenset(("KSampler", "KSamplerAdvanced", "SamplerCustom",
                      "SamplerCustomAdvanced"))
ENCODERS = frozenset(("CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeSDXLRefiner"))
MODEL_PATCHES = frozenset(("CFGGuider", "BasicGuider", "ModelSamplingDiscrete",
                           "ModelSamplingContinuousEDM", "ModelSamplingSD3",
                           "ModelSamplingAuraFlow", "ModelSamplingFlux", "CLIPSetLastLayer"))
FLOW_NODES = ENCODERS | SAMPLERS | frozenset(("LLMPatternExtract", "CFGGuider", "BasicGuider",
                                             "ConditioningCombine", "ConditioningConcat",
                                             "ConditioningAverage", "ConditioningSetArea",
                                             "ConditioningSetMask", "LTXVConditioning",
                                             "SVD_img2vid_Conditioning", "WanImageToVideo", "WanFirstLastFrameToVideo"))
SAMPLER_SETTINGS = frozenset(("steps", "cfg", "sampler_name", "scheduler", "denoise",
                              "seed", "noise_seed", "add_noise", "start_at_step",
                              "end_at_step", "return_with_leftover_noise"))
SETTINGS_BY_NODE = {name: SAMPLER_SETTINGS for name in SAMPLERS}
SETTINGS_BY_NODE.update({
    "LoraLoader": frozenset(("strength_model", "strength_clip")),
    "LoraLoaderModelOnly": frozenset(("strength_model",)),
    "RandomNoise": frozenset(("noise_seed",)),
    "KSamplerSelect": frozenset(("sampler_name",)),
    "BasicScheduler": frozenset(("scheduler", "steps", "denoise")),
    "KarrasScheduler": frozenset(("steps",)),
    "ExponentialScheduler": frozenset(("steps",)),
    "SDTurboScheduler": frozenset(("steps", "denoise")),
    "AlignYourStepsScheduler": frozenset(("steps", "denoise")),
    "CFGGuider": frozenset(("cfg",)),
    "FluxGuidance": frozenset(("guidance",)),
    "CLIPSetLastLayer": frozenset(("stop_at_clip_layer",)),
})


def _id(value):
    value = str(value)
    return value if SAFE_ID.fullmatch(value) else None


def _filename(value):
    if not isinstance(value, str):
        return None
    value = value.replace("\\", "/")
    if not SAFE_NAME.fullmatch(value):
        return None
    if value.startswith("/") or any(part in ("", ".", "..") for part in value.split("/")):
        return None
    return value


def safe_filename(value):
    """Sanitize an optional user-supplied model label, not a filesystem path."""
    name = _filename(value)
    return name if name and "/" not in name else None


def _type(value):
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return value.upper() if isinstance(value, str) and re.fullmatch(r"[A-Za-z_]{1,40}", value) else None


def _schema(schema):
    if isinstance(schema, dict):
        inputs = schema.get("inputs", {})
        outputs = schema.get("outputs", ())
    else:
        inputs = {}
        try:
            groups = schema.INPUT_TYPES()
            for group in ("required", "optional"):
                inputs.update(groups.get(group, {}))
        except (AttributeError, TypeError, ValueError):
            pass
        outputs = getattr(schema, "RETURN_TYPES", ())
    if not isinstance(inputs, dict):
        inputs = {}
    if isinstance(outputs, dict):
        outputs = list(outputs.values())
    if not isinstance(outputs, (list, tuple)):
        outputs = ()
    combos = {k: tuple(itertools.islice(v[0], 256)) for k, v in inputs.items()
              if isinstance(v, (list, tuple)) and v and isinstance(v[0], (list, tuple))}
    return ({k: ("LITERAL_ARRAY" if isinstance(v, (list, tuple)) and v
                  and isinstance(v[0], (list, tuple)) else _type(v)) for k, v in inputs.items()
             if isinstance(k, str) and SAFE_CLASS.fullmatch(k)},
            [_type(v) for v in outputs[:32]], combos)


def _link(value):
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and _id(value[0]) and isinstance(value[1], int)
            and not isinstance(value[1], bool) and 0 <= value[1] < 128):
        return (_id(value[0]), value[1])
    return None


def _value(key, value):
    if key in INTEGER_SETTINGS:
        return value if isinstance(value, int) and not isinstance(value, bool) and abs(value) <= 10**18 else None
    if key in FLOAT_SETTINGS:
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and abs(value) <= 10**18 else None
    if key in CHOICE_SETTINGS:
        if isinstance(value, bool) and key in ("add_noise", "return_with_leftover_noise"):
            return value
        return value if isinstance(value, str) and value in CHOICE_SETTINGS[key] else None
    return None
