'''
 * SeeSR-Referring: SeeSR trained with RefCOCO referring-expression answers
 * Adapted from train_seesr.py.
 *
 * The only conceptual change from train_seesr.py is the text-conditioning
 * branch: instead of tokenizing a saved RAM "tag" string with the SD2 CLIP
 * tokenizer/text_encoder, the RefCOCO `answer` string is encoded with
 * Wan2.2's T5EncoderModel (loaded the same way as
 * wan/image2video.py:WanI2V.__init__, around line 88) and mapped to the
 * UNet/ControlNet cross-attention dimension with a small trainable
 * projection (T5TextProjection). That projection is the part that gets
 * finetuned, since the T5 encoder itself was trained on video captions, not
 * RefCOCO-style referring expressions. The RAM/DAPE image-tagging branch
 * (image_encoder_hidden_states) is untouched. RefCOCO's bounding boxes are
 * not used here.
'''

import argparse
import logging
import math
import os
from pathlib import Path

import accelerate
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from packaging import version
from PIL import Image, ImageDraw
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler
from models.controlnet import ControlNetModel
from models.unet_2d_condition import UNet2DConditionModel
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from diffusers.utils.import_utils import is_xformers_available

from dataloaders.refcoco_dataset import RefCOCOAnswerDataset, load_refcoco_sample, scale_bbox_to_target
from models.wan_t5_text_encoder import T5TextProjection, encode_answers, load_wan_t5_encoder
from pipelines.pipeline_seesr import StableDiffusionControlNetPipeline
from utils.wavelet_color_fix import adain_color_fix

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.21.0.dev0")

logger = get_logger(__name__)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="SeeSR referring-expression training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="preset/models/stable-diffusion-2-base",
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--controlnet_model_name_or_path",
        type=str,
        default=None,
        help="Path to pretrained controlnet model or model identifier from huggingface.co/models."
        " If not specified controlnet weights are initialized from unet.",
    )
    parser.add_argument(
        "--unet_model_name_or_path",
        type=str,
        default=None,
        help="Path to pretrained unet model or model identifier from huggingface.co/models."
        " If not specified controlnet weights are initialized from unet.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained model identifier from huggingface.co/models. Trainable model components should be"
            " float32 precision."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./experience/referring",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=2, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Save a checkpoint of the training state every X updates.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="SeeSR-Referring",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )

    parser.add_argument("--null_text_ratio", type=float, default=0.5)
    parser.add_argument("--ram_ft_path", type=str, default=None)
    parser.add_argument(
        '--trainable_modules', nargs='*', type=str, default=[],
        help=(
            "UNet submodule name suffixes to unfreeze (e.g. image_attentions). Empty by default: this script only"
            " swaps the text-conditioning source, so the pretrained unet weights (including image_attentions, which"
            " consumes the untouched RAM/DAPE branch) don't need to be retrained."
        ),
    )
    parser.add_argument(
        "--finetune_controlnet", action="store_true",
        help=(
            "Also train the full controlnet instead of freezing it. Off by default: the pretrained controlnet"
            " (loaded via --controlnet_model_name_or_path) already works, and only the T5 projection needs to adapt"
            " to the new text-embedding source."
        ),
    )
    parser.add_argument(
        "--train_from_scratch", action="store_true",
        help=(
            "Initialize controlnet via ControlNetModel.from_unet(...) instead of loading"
            " --controlnet_model_name_or_path, even if that flag is also given. This only controls how controlnet"
            " starts out; combine with --finetune_controlnet and --trainable_modules image_attentions to actually"
            " train the freshly-initialized weights instead of leaving them frozen."
        ),
    )

    # RefCOCO
    parser.add_argument("--refcoco_root", type=str, default="/work/a28133781/datasets/RefCOCO")
    parser.add_argument(
        "--refcoco_split",
        type=str,
        default="val",
        help=(
            "lmms-lab-encoder/RefCOCO only ships val/test/testA/testB splits (no train split), so 'val' is used as"
            " the training split by default. Point --refcoco_split at 'testA' or 'testB' for held-out evaluation."
        ),
    )
    parser.add_argument("--upscale", type=int, default=4, help="Downsample factor used to synthesize the LQ input.")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument(
        "--use_bbox_loss_mask", action="store_true",
        help=(
            "Oracle strict-selective-mode experiment: restrict the diffusion loss to RefCOCO's"
            " human-annotated bbox for that expression (not a learned prediction - see the"
            " referring-SR discussion this flag comes from). Pixels outside the box get no training"
            " signal, since at composition time they'd just be replaced by a bicubic upsample of the"
            " LQ input anyway."
        ),
    )

    # Wan2.2 T5EncoderModel (see wan/image2video.py, WanI2V.__init__)
    parser.add_argument("--wan_repo_path", type=str, default="/home/a28133781/work/super_resolution/Wan2.2")
    parser.add_argument("--wan_checkpoint_dir", type=str, default="models/Wan2.2")
    parser.add_argument("--t5_checkpoint", type=str, default="models_t5_umt5-xxl-enc-bf16.pth")
    parser.add_argument("--t5_tokenizer", type=str, default="google/umt5-xxl")
    parser.add_argument("--t5_text_len", type=int, default=512)
    parser.add_argument("--t5_dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--t5_cpu", action="store_true", help="Keep the frozen T5 encoder on CPU to save GPU memory.")

    # Validation: generate one fixed (image, answer) sample at every checkpoint so progress can be
    # compared visually across checkpoints (same image/text every time, only the weights change).
    parser.add_argument("--disable_validation", action="store_true", help="Skip validation image generation.")
    parser.add_argument(
        "--validation_steps", type=int, default=None,
        help="How often to generate the validation image, independent of --checkpointing_steps"
        " (e.g. a validation image every 500 steps while only checkpointing every 2000). Defaults"
        " to --checkpointing_steps if not set.",
    )
    parser.add_argument("--validation_refcoco_split", type=str, default="testA", help="Held-out split (not used for training) to draw the fixed validation sample from.")
    parser.add_argument("--validation_refcoco_index", type=int, default=0)
    parser.add_argument("--validation_resolution", type=int, default=512, help="Kept modest on purpose: a full --upscale-sized image would make tiled VAE dominate every checkpoint's wall time.")
    parser.add_argument("--validation_num_inference_steps", type=int, default=20)
    parser.add_argument("--validation_guidance_scale", type=float, default=5.5)
    parser.add_argument("--validation_negative_prompt", type=str, default="dotted, noise, blur, lowres, smooth")

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.resolution % 8 != 0:
        raise ValueError(
            "`--resolution` must be divisible by 8 for consistently sized encoded images between the VAE and the controlnet encoder."
        )

    if args.validation_steps is None:
        args.validation_steps = args.checkpointing_steps

    return args


# def main(args):
args = parse_args()
logging_dir = Path(args.output_dir, args.logging_dir)


from accelerate import DistributedDataParallelKwargs
ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

accelerator = Accelerator(
    gradient_accumulation_steps=args.gradient_accumulation_steps,
    mixed_precision=args.mixed_precision,
    log_with=args.report_to,
    project_config=accelerator_project_config,
    kwargs_handlers=[ddp_kwargs]
)

# Make one log on every process with the configuration for debugging.
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger.info(accelerator.state, main_process_only=False)
if accelerator.is_local_main_process:
    transformers.utils.logging.set_verbosity_warning()
    diffusers.utils.logging.set_verbosity_info()
else:
    transformers.utils.logging.set_verbosity_error()
    diffusers.utils.logging.set_verbosity_error()

# If passed along, set the training seed now.
if args.seed is not None:
    set_seed(args.seed)

# Handle the repository creation
if accelerator.is_main_process:
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

# Load scheduler and models
noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision)

if args.unet_model_name_or_path:
    # resume from self-train
    logger.info("Loading unet weights from self-train")
    unet = UNet2DConditionModel.from_pretrained_orig(
        args.pretrained_model_name_or_path, args.unet_model_name_or_path, subfolder="unet", revision=args.revision, use_image_cross_attention=True
    )
else:
    # resume from pretrained SD
    logger.info("Loading unet weights from SD")
    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", revision=args.revision, use_image_cross_attention=True
    )
    print(f'===== if use ram encoder? {unet.config.use_image_cross_attention}')

if args.train_from_scratch:
    # ignore --controlnet_model_name_or_path even if given: start the conditioning
    # branch from a fresh init instead of the checkpoint trained on CLIP+RAM tags.
    logger.info("Initializing controlnet weights from unet (--train_from_scratch)")
    controlnet = ControlNetModel.from_unet(unet, use_image_cross_attention=True)
elif args.controlnet_model_name_or_path:
    # resume from self-train
    logger.info("Loading existing controlnet weights")
    controlnet = ControlNetModel.from_pretrained(args.controlnet_model_name_or_path, subfolder="controlnet")

else:
    logger.info("Initializing controlnet weights from unet")
    controlnet = ControlNetModel.from_unet(unet, use_image_cross_attention=True)

# Wan2.2 T5EncoderModel replaces the CLIP tokenizer/text_encoder used by train_seesr.py.
# The T5 encoder stays frozen (like train_seesr.py's text_encoder); only the projection
# that maps its 4096-dim output to the UNet's cross-attention dim is trained.
cross_attention_dim = unet.config.cross_attention_dim
if isinstance(cross_attention_dim, (list, tuple)):
    cross_attention_dim = cross_attention_dim[0]

logger.info("Loading Wan2.2 T5EncoderModel (frozen)")
t5_text_encoder = load_wan_t5_encoder(args, accelerator.device)
text_proj = T5TextProjection(cross_attention_dim=int(cross_attention_dim))


# `accelerate` 0.16.0 will have better support for customized saving
if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    # unet/controlnet are multi-GB. When they're frozen (the default: only text_proj
    # trains), re-writing them at every checkpoint is pure waste - they're byte-identical
    # to --unet_model_name_or_path / --controlnet_model_name_or_path, which is already on
    # disk. Only write them here if this run actually trains them.
    def save_model_hook(models, weights, output_dir):
        assert len(models) == 3
        for i, model in enumerate(models):
            if isinstance(model, UNet2DConditionModel):
                if len(args.trainable_modules) > 0:
                    model.save_pretrained(os.path.join(output_dir, "unet"))
            elif isinstance(model, ControlNetModel):
                if args.finetune_controlnet:
                    model.save_pretrained(os.path.join(output_dir, "controlnet"))
            else:
                torch.save(model.state_dict(), os.path.join(output_dir, "t5_text_proj.pt"))
            # make sure to pop weight so that corresponding model is not saved again
            weights.pop()

    def load_model_hook(models, input_dir):
        assert len(models) == 3
        for i in range(len(models)):
            # pop models so that they are not loaded again
            model = models.pop()

            if isinstance(model, UNet2DConditionModel):
                if len(args.trainable_modules) == 0:
                    continue  # frozen: already holds the correct (unchanged) weights
                load_model = UNet2DConditionModel.from_pretrained(input_dir, subfolder="unet")
                model.register_to_config(**load_model.config)
                model.load_state_dict(load_model.state_dict())
                del load_model
            elif isinstance(model, ControlNetModel):
                if not args.finetune_controlnet:
                    continue  # frozen: already holds the correct (unchanged) weights
                load_model = ControlNetModel.from_pretrained(input_dir, subfolder="controlnet")
                model.register_to_config(**load_model.config)
                model.load_state_dict(load_model.state_dict())
                del load_model
            else:
                state_dict = torch.load(os.path.join(input_dir, "t5_text_proj.pt"), map_location="cpu")
                model.load_state_dict(state_dict)

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

vae.requires_grad_(False)
unet.requires_grad_(False)
text_proj.train()

if args.finetune_controlnet:
    controlnet.train()
else:
    print('controlnet is frozen: only the T5 projection is trained.')
    controlnet.requires_grad_(False)
    controlnet.eval()

## release the cross-attention part in the unet (empty --trainable_modules by default: nothing is unfrozen).
for name, module in unet.named_modules():
    if name.endswith(tuple(args.trainable_modules)):
        print(f'{name} in <unet> will be optimized.' )
        for params in module.parameters():
            params.requires_grad = True

## init the RAM or DAPE model
from ram.models.ram_lora import ram
if args.ram_ft_path is None:
    print("======== USE Original RAM ========")
else:
    print("==============")
    print(f"USE FT RAM FROM: {args.ram_ft_path}")
    print("==============")

RAM = ram(pretrained='preset/models/ram_swin_large_14m.pth',
            pretrained_condition=args.ram_ft_path,
            image_size=384,
            vit='swin_l')
RAM.eval()

if args.enable_xformers_memory_efficient_attention:
    if is_xformers_available():
        import xformers

        xformers_version = version.parse(xformers.__version__)
        if xformers_version == version.parse("0.0.16"):
            logger.warn(
                "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
            )
        unet.enable_xformers_memory_efficient_attention()
        controlnet.enable_xformers_memory_efficient_attention()
    else:
        raise ValueError("xformers is not available. Make sure it is installed correctly")

if args.gradient_checkpointing:
    unet.enable_gradient_checkpointing()
    controlnet.enable_gradient_checkpointing()

# Check that all trainable models are in full precision
low_precision_error_string = (
    " Please make sure to always have all model weights in full float32 precision when starting training - even if"
    " doing mixed precision training, copy of the weights should still be float32."
)

if accelerator.unwrap_model(controlnet).dtype != torch.float32:
    raise ValueError(
        f"Controlnet loaded as datatype {accelerator.unwrap_model(controlnet).dtype}. {low_precision_error_string}"
    )
if accelerator.unwrap_model(unet).dtype != torch.float32:
    raise ValueError(
        f"Unet loaded as datatype {accelerator.unwrap_model(unet).dtype}. {low_precision_error_string}"
    )


# Enable TF32 for faster training on Ampere GPUs,
# cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
if args.allow_tf32:
    torch.backends.cuda.matmul.allow_tf32 = True

if args.scale_lr:
    args.learning_rate = (
        args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
    )

# Use 8-bit Adam for lower memory usage or to fine-tune the model in 16GB GPUs
if args.use_8bit_adam:
    try:
        import bitsandbytes as bnb
    except ImportError:
        raise ImportError(
            "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
        )

    optimizer_class = bnb.optim.AdamW8bit
else:
    optimizer_class = torch.optim.AdamW

# Optimizer creation: only params with requires_grad=True end up here, so this is
# just text_proj unless --finetune_controlnet / --trainable_modules opt more back in.
print(f'=================Optimize trainable parameters ======================')
params_to_optimize = [
    p for p in list(controlnet.parameters()) + list(unet.parameters()) + list(text_proj.parameters())
    if p.requires_grad
]
print(f'trainable parameter tensors: {len(params_to_optimize)}')


print(f'start to load optimizer...')

optimizer = optimizer_class(
    params_to_optimize,
    lr=args.learning_rate,
    betas=(args.adam_beta1, args.adam_beta2),
    weight_decay=args.adam_weight_decay,
    eps=args.adam_epsilon,
)

train_dataset = RefCOCOAnswerDataset(
    refcoco_root=args.refcoco_root,
    split=args.refcoco_split,
    resolution=args.resolution,
    upscale=args.upscale,
    null_text_ratio=args.null_text_ratio,
    max_samples=args.max_train_samples,
    include_bbox_mask=args.use_bbox_loss_mask,
)

train_dataloader = torch.utils.data.DataLoader(
    train_dataset,
    num_workers=args.dataloader_num_workers,
    batch_size=args.train_batch_size,
    shuffle=True
)


# Scheduler and math around the number of training steps.
overrode_max_train_steps = False
num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
if args.max_train_steps is None:
    args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    overrode_max_train_steps = True

lr_scheduler = get_scheduler(
    args.lr_scheduler,
    optimizer=optimizer,
    num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
    num_training_steps=args.max_train_steps * accelerator.num_processes,
    num_cycles=args.lr_num_cycles,
    power=args.lr_power,
)

# Prepare everything with our `accelerator`. The frozen T5 encoder is kept out of
# `prepare` (same as train_seesr.py keeps the frozen CLIP text_encoder out of it);
# only the trainable projection needs gradient sync.
controlnet, unet, text_proj, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
    controlnet, unet, text_proj, optimizer, train_dataloader, lr_scheduler
)

# For mixed precision training we cast the vae weights to half-precision
# as this model is only used for inference, keeping weights in full precision is not required.
weight_dtype = torch.float32
if accelerator.mixed_precision == "fp16":
    weight_dtype = torch.float16
elif accelerator.mixed_precision == "bf16":
    weight_dtype = torch.bfloat16

# Move vae, RAM to device and cast to weight_dtype. The T5 encoder keeps its own
# --t5_dtype (and stays on CPU if --t5_cpu is set).
vae.to(accelerator.device, dtype=weight_dtype)
RAM.to(accelerator.device, dtype=weight_dtype)

# Fixed (image, question, answer) validation sample: the same one every checkpoint, so only the
# weights change across the saved images. Skippable via --disable_validation.
run_validation = None
if not args.disable_validation and accelerator.is_main_process:
    val_dir = os.path.join(args.output_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)

    val_image, val_question, val_answer, val_bbox, val_sample_name = load_refcoco_sample(
        args.refcoco_root, args.validation_refcoco_split, args.validation_refcoco_index
    )
    with open(os.path.join(val_dir, "sample.txt"), "w") as f:
        f.write(
            f"file_name: {val_sample_name}\nsplit: {args.validation_refcoco_split}\n"
            f"index: {args.validation_refcoco_index}\nquestion: {val_question}\nanswer: {val_answer}\n"
            f"gt_reference: gt_reference.png\nlq_input: lq_input.png (feed this into test_seesr.py"
            f" --image_path to compare against the original pipeline on the exact same input)\n"
        )

    # RefCOCO's ground-truth bbox, scaled into validation_resolution x validation_resolution space
    # once (val_image's size never changes across checkpoints), drawn as a red outline on every
    # saved validation image purely for visual reference - not used as a loss/compute mask here.
    val_box = scale_bbox_to_target(val_bbox, val_image.width, val_image.height, args.validation_resolution, args.validation_resolution)

    def draw_val_box(pil_image):
        if val_box is None:
            return pil_image
        pil_image = pil_image.copy()
        ImageDraw.Draw(pil_image).rectangle(val_box, outline=(255, 0, 0), width=3)
        return pil_image

    # Same bicubic down/up-sample degradation as RefCOCOAnswerDataset, kept at a modest fixed
    # resolution (not --upscale-sized) so tiled VAE doesn't dominate every checkpoint's wall time.
    val_gt = val_image.resize((args.validation_resolution, args.validation_resolution), Image.LANCZOS)
    val_gt_tensor = transforms.ToTensor()(val_gt)
    val_low_res_size = max(1, args.validation_resolution // args.upscale)
    val_lq_tensor = F.interpolate(val_gt_tensor.unsqueeze(0), size=(val_low_res_size, val_low_res_size), mode="bicubic", align_corners=False)
    val_lq_tensor = F.interpolate(val_lq_tensor, size=(args.validation_resolution, args.validation_resolution), mode="bicubic", align_corners=False)
    val_lq_tensor = val_lq_tensor.clamp(0.0, 1.0)
    val_lq_image = transforms.ToPILImage()(val_lq_tensor.squeeze(0))

    # Saved once so this exact input can be fed into test_seesr.py / test_referring.py for an
    # apples-to-apples comparison against the original pipeline - gt_reference.png is just for
    # visual reference, lq_input.png is the actual --image_path to use for that comparison.
    draw_val_box(val_gt).save(os.path.join(val_dir, "gt_reference.png"))
    val_lq_image.save(os.path.join(val_dir, "lq_input.png"))

    ram_mean = torch.tensor([0.485, 0.456, 0.406], device=accelerator.device, dtype=weight_dtype).view(1, 3, 1, 1)
    ram_std = torch.tensor([0.229, 0.224, 0.225], device=accelerator.device, dtype=weight_dtype).view(1, 3, 1, 1)
    with torch.no_grad():
        val_ram_input = F.interpolate(val_lq_tensor, size=(384, 384), mode="bicubic").clamp(0.0, 1.0)
        val_ram_input = val_ram_input.to(accelerator.device, dtype=weight_dtype)
        val_ram_input = (val_ram_input - ram_mean) / ram_std
        val_ram_encoder_hidden_states = RAM.generate_image_embeds(val_ram_input)

    # CLIP text_encoder/tokenizer are only here because pipeline_seesr.py's _encode_prompt()
    # unconditionally reads self.text_encoder.dtype even when prompt_embeds is passed directly;
    # they're frozen and never used to actually encode text (prompt_embeds always comes from T5).
    val_text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision)
    val_tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision)
    val_feature_extractor = CLIPImageProcessor.from_pretrained(f"{args.pretrained_model_name_or_path}/feature_extractor")
    val_text_encoder.requires_grad_(False)
    val_text_encoder.to(accelerator.device, dtype=weight_dtype)
    val_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    # Built once and reused: unet/controlnet here are unwrapped references to the same modules
    # being trained, so later validation calls automatically see the current (updated) weights.
    val_pipeline = StableDiffusionControlNetPipeline(
        vae=vae, text_encoder=val_text_encoder, tokenizer=val_tokenizer, feature_extractor=val_feature_extractor,
        unet=accelerator.unwrap_model(unet), controlnet=accelerator.unwrap_model(controlnet),
        scheduler=val_scheduler, safety_checker=None, requires_safety_checker=False,
    )
    val_pipeline._init_tiled_vae(encoder_tile_size=1024, decoder_tile_size=224)
    val_pipeline.set_progress_bar_config(disable=True)

    def run_validation(step):
        val_unet = accelerator.unwrap_model(unet)
        val_controlnet = accelerator.unwrap_model(controlnet)
        unet_was_training = val_unet.training
        controlnet_was_training = val_controlnet.training
        val_unet.eval()
        val_controlnet.eval()
        text_proj.eval()

        with torch.no_grad():
            t5_embeds = encode_answers(t5_text_encoder, [val_answer, args.validation_negative_prompt], accelerator.device, args.t5_cpu)
            embeds = text_proj(t5_embeds).to(dtype=weight_dtype)
            prompt_embeds, negative_prompt_embeds = embeds[0:1], embeds[1:2]

            generator = torch.Generator(device=accelerator.device)
            if args.seed is not None:
                generator.manual_seed(args.seed)

            with torch.autocast("cuda"):
                image = val_pipeline(
                    prompt=None,
                    image=val_lq_image,
                    num_inference_steps=args.validation_num_inference_steps,
                    generator=generator,
                    height=args.validation_resolution,
                    width=args.validation_resolution,
                    guidance_scale=args.validation_guidance_scale,
                    start_point="lr",
                    ram_encoder_hidden_states=val_ram_encoder_hidden_states,
                    latent_tiled_size=96,
                    latent_tiled_overlap=4,
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    args=args,
                ).images[0]

            image = adain_color_fix(image, val_lq_image)
            save_path = os.path.join(val_dir, f"checkpoint-{step}.png")
            draw_val_box(image).save(save_path)
            logger.info(f"Saved validation image to {save_path}")

        if unet_was_training:
            val_unet.train()
        if controlnet_was_training:
            val_controlnet.train()
        text_proj.train()

num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
if overrode_max_train_steps:
    args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
# Afterwards we recalculate our number of training epochs
args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)


# We need to initialize the trackers we use, and also store our configuration.
# The trackers initializes automatically on the main process.
if accelerator.is_main_process:
    tracker_config = dict(vars(args))
    tracker_config.pop("trainable_modules")
    accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

# Train!
total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

logger.info("***** Running training *****")
logger.info(f"  Num examples = {len(train_dataset)}")
logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
logger.info(f"  Num Epochs = {args.num_train_epochs}")
logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
logger.info(f"  Total optimization steps = {args.max_train_steps}")
global_step = 0
first_epoch = 0

# Potentially load in the weights and states from a previous save
if args.resume_from_checkpoint:
    if args.resume_from_checkpoint != "latest":
        path = os.path.basename(args.resume_from_checkpoint)
    else:
        # Get the most recent checkpoint
        dirs = os.listdir(args.output_dir)
        dirs = [d for d in dirs if d.startswith("checkpoint")]
        dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
        path = dirs[-1] if len(dirs) > 0 else None

    if path is None:
        accelerator.print(
            f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
        )
        args.resume_from_checkpoint = None
        initial_global_step = 0
    else:
        accelerator.print(f"Resuming from checkpoint {path}")
        accelerator.load_state(os.path.join(args.output_dir, path))
        global_step = int(path.split("-")[1])

        initial_global_step = global_step
        first_epoch = global_step // num_update_steps_per_epoch
else:
    initial_global_step = 0

progress_bar = tqdm(
    range(0, args.max_train_steps),
    initial=initial_global_step,
    desc="Steps",
    # Only show the progress bar once on each machine.
    disable=not accelerator.is_local_main_process,
)


for epoch in range(first_epoch, args.num_train_epochs):
    for step, batch in enumerate(train_dataloader):
        with accelerator.accumulate(controlnet), accelerator.accumulate(unet), accelerator.accumulate(text_proj):
            pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
            # Convert images to latent space
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            # Sample noise that we'll add to the latents
            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            # Sample a random timestep for each image
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
            timesteps = timesteps.long()

            # Add noise to the latents according to the noise magnitude at each timestep
            # (this is the forward diffusion process)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # RefCOCO answer text -> Wan2.2 T5EncoderModel (frozen) -> trainable projection
            answer_texts = list(batch["answer_text"])
            t5_embeds = encode_answers(t5_text_encoder, answer_texts, accelerator.device, args.t5_cpu)
            encoder_hidden_states = text_proj(t5_embeds)

            controlnet_image = batch["conditioning_pixel_values"].to(accelerator.device, dtype=weight_dtype)

            # extract soft semantic label
            with torch.no_grad():
                ram_image = batch["ram_values"].to(accelerator.device, dtype=weight_dtype)
                ram_encoder_hidden_states = RAM.generate_image_embeds(ram_image)

            down_block_res_samples, mid_block_res_sample = controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=controlnet_image,
                return_dict=False,
                image_encoder_hidden_states=ram_encoder_hidden_states,
            )

            # Predict the noise residual
            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=[
                    sample.to(dtype=weight_dtype) for sample in down_block_res_samples
                ],
                mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype),
                image_encoder_hidden_states=ram_encoder_hidden_states,
            ).sample

            # Get the target for loss depending on the prediction type
            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

            if args.use_bbox_loss_mask:
                # Oracle strict-selective-mode: only the RefCOCO bbox region contributes to the loss.
                # Downsample the (B,1,resolution,resolution) pixel-space mask to the latent grid with
                # nearest so it stays a hard 0/1 mask, then broadcast over the 4 latent channels.
                target_mask = batch["target_mask"].to(accelerator.device, dtype=torch.float32)
                latent_mask = F.interpolate(target_mask, size=model_pred.shape[-2:], mode="nearest")
                mse_map = (model_pred.float() - target.float()).pow(2)
                mask_count = latent_mask.sum() * mse_map.shape[1]
                if mask_count > 0:
                    loss = (mse_map * latent_mask).sum() / mask_count
                else:
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
            else:
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=args.set_grads_to_none)

        # Checks if the accelerator has performed an optimization step behind the scenes
        if accelerator.sync_gradients:
            progress_bar.update(1)
            global_step += 1

            if accelerator.is_main_process:
                if global_step % args.checkpointing_steps == 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    logger.info(f"Saved state to {save_path}")

                if global_step % args.validation_steps == 0 and run_validation is not None:
                    run_validation(global_step)

        logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
        progress_bar.set_postfix(**logs)
        accelerator.log(logs, step=global_step)

        if global_step >= args.max_train_steps:
            break

# Create the pipeline using using the trained modules and save it.
# NOTE: train_seesr.py saves controlnet/unet directly into args.output_dir, which
# makes the two save_pretrained calls collide (both write config.json /
# diffusion_pytorch_model.bin into the same folder). Saving into unet/ and
# controlnet/ subfolders instead keeps this final save loadable with
# subfolder="unet" / subfolder="controlnet", matching every checkpoint-N folder
# produced by save_model_hook above and matching how test_referring.py loads it.
# Like save_model_hook, skip re-writing unet/controlnet here when they're frozen
# (the default): point --seesr_model_path at args.unet_model_name_or_path /
# args.controlnet_model_name_or_path instead and just load t5_text_proj.pt from here.
accelerator.wait_for_everyone()
if accelerator.is_main_process:
    if args.finetune_controlnet:
        controlnet = accelerator.unwrap_model(controlnet)
        controlnet.save_pretrained(os.path.join(args.output_dir, "controlnet"))

    if len(args.trainable_modules) > 0:
        unet = accelerator.unwrap_model(unet)
        unet.save_pretrained(os.path.join(args.output_dir, "unet"))

    text_proj = accelerator.unwrap_model(text_proj)
    torch.save(text_proj.state_dict(), os.path.join(args.output_dir, "t5_text_proj.pt"))

accelerator.end_training()
