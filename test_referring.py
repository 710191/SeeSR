'''
 * SeeSR-Referring inference: same pipeline as test_seesr.py, but the text
 * prompt is not built from RAM tags + CLIP tokenizer. Instead a RefCOCO
 * answer string (or any free-form sentence via --answer) is encoded with
 * Wan2.2's T5EncoderModel and mapped to prompt_embeds with the T5TextProjection
 * trained by train_referring.py. RefCOCO's bounding boxes are not used.
'''
import os
import sys
sys.path.append(os.getcwd())
import glob
import argparse

import torch
import torch.utils.checkpoint

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDPMScheduler
from diffusers.utils.import_utils import is_xformers_available
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer
from PIL import Image

from pipelines.pipeline_seesr import StableDiffusionControlNetPipeline
from utils.wavelet_color_fix import wavelet_color_fix, adain_color_fix

from ram.models.ram_lora import ram
from dataloaders.refcoco_dataset import load_refcoco_sample, scale_bbox_to_target
from models.wan_t5_text_encoder import T5TextProjection, encode_answers, load_wan_t5_encoder

from torchvision import transforms

logger = get_logger(__name__, log_level="INFO")

tensor_transforms = transforms.Compose([
                transforms.ToTensor(),
            ])

ram_transforms = transforms.Compose([
            transforms.Resize((384, 384)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def load_seesr_pipeline(args, accelerator, enable_xformers_memory_efficient_attention):

    from models.controlnet import ControlNetModel
    from models.unet_2d_condition import UNet2DConditionModel

    # Load scheduler and models. The CLIP text_encoder/tokenizer are kept only
    # because pipeline_seesr.py's _encode_prompt() unconditionally reads
    # self.text_encoder.dtype even when prompt_embeds is supplied directly; they
    # are frozen and never actually used to encode text. The real prompt comes
    # from the Wan2.2 T5 encoder + T5TextProjection via prompt_embeds below.
    scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_path, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_path, subfolder="text_encoder")
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_path, subfolder="tokenizer")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_path, subfolder="vae")
    feature_extractor = CLIPImageProcessor.from_pretrained(f"{args.pretrained_model_path}/feature_extractor")
    unet = UNet2DConditionModel.from_pretrained(args.seesr_model_path, subfolder="unet")
    controlnet = ControlNetModel.from_pretrained(args.seesr_model_path, subfolder="controlnet")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    controlnet.requires_grad_(False)

    if enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            unet.enable_xformers_memory_efficient_attention()
            controlnet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    validation_pipeline = StableDiffusionControlNetPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, feature_extractor=feature_extractor,
        unet=unet, controlnet=controlnet, scheduler=scheduler, safety_checker=None, requires_safety_checker=False,
    )

    validation_pipeline._init_tiled_vae(encoder_tile_size=args.vae_encoder_tiled_size, decoder_tile_size=args.vae_decoder_tiled_size)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    text_encoder.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)
    controlnet.to(accelerator.device, dtype=weight_dtype)

    return validation_pipeline, weight_dtype


def load_tag_model(args, device='cuda'):
    model = ram(pretrained='preset/models/ram_swin_large_14m.pth',
                pretrained_condition=args.ram_ft_path,
                image_size=384,
                vit='swin_l')
    model.eval()
    model.to(device)
    return model


def load_text_proj(args, cross_attention_dim, device, dtype):
    text_proj = T5TextProjection(cross_attention_dim=int(cross_attention_dim))
    state_dict = torch.load(args.t5_proj_path, map_location="cpu")
    text_proj.load_state_dict(state_dict)
    text_proj.eval().to(device, dtype=dtype)
    return text_proj


def get_prompt_and_negative_embeds(args, t5_text_encoder, text_proj, answer_text, negative_text, device, dtype):
    # Encode both strings in one T5 call so they get padded to the same sequence
    # length: pipeline_seesr.py concatenates negative/positive embeds along the
    # batch dim for classifier-free guidance, which requires matching shapes.
    with torch.no_grad():
        t5_embeds = encode_answers(t5_text_encoder, [answer_text, negative_text], device, args.t5_cpu)
        embeds = text_proj(t5_embeds).to(dtype=dtype)
    return embeds[0:1], embeds[1:2]


def main(args, enable_xformers_memory_efficient_attention=True):
    os.makedirs(args.output_dir, exist_ok=True)

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
    )

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        accelerator.init_trackers("SeeSR-Referring")

    pipeline, weight_dtype = load_seesr_pipeline(args, accelerator, enable_xformers_memory_efficient_attention)
    ram_model = load_tag_model(args, accelerator.device)

    cross_attention_dim = pipeline.unet.config.cross_attention_dim
    if isinstance(cross_attention_dim, (list, tuple)):
        cross_attention_dim = cross_attention_dim[0]

    t5_text_encoder = load_wan_t5_encoder(args, accelerator.device)
    text_proj = load_text_proj(args, cross_attention_dim, accelerator.device, weight_dtype)

    if accelerator.is_main_process:
        generator = torch.Generator(device=accelerator.device)
        if args.seed is not None:
            generator.manual_seed(args.seed)

        if args.refcoco_index is not None:
            image, question_text, answer_text, bbox, sample_name = load_refcoco_sample(args.refcoco_root, args.refcoco_split, args.refcoco_index)
            samples = [(image, answer_text, bbox, sample_name)]
        elif args.image_path is not None and os.path.isdir(args.image_path):
            image_names = sorted(glob.glob(f'{args.image_path}/*.*'))
            samples = [(Image.open(name).convert("RGB"), args.answer, None, os.path.splitext(os.path.basename(name))[0]) for name in image_names]
        else:
            if args.image_path is None or args.answer is None:
                raise ValueError("Provide either --refcoco_index, or both --image_path and --answer.")
            image = Image.open(args.image_path).convert("RGB")
            samples = [(image, args.answer, None, os.path.splitext(os.path.basename(args.image_path))[0])]

        for sample_idx_outer, (validation_image, answer_text, bbox, sample_name) in enumerate(samples):
            print(f'================== process {sample_idx_outer} imgs... ===================')
            print(f'answer_text: {answer_text}')

            # Always resolve negative_prompt_embeds to a real tensor (never None): pipeline_seesr.py
            # falls back to self.tokenizer(...) for the unconditional branch when it is None, and no
            # tokenizer is actually wired up to a text source here.
            prompt_embeds, negative_prompt_embeds = get_prompt_and_negative_embeds(
                args, t5_text_encoder, text_proj, answer_text, args.negative_prompt or "", accelerator.device, weight_dtype
            )

            raw_image = validation_image
            ori_width, ori_height = validation_image.size
            rscale = args.upscale
            if ori_width < args.process_size // rscale or ori_height < args.process_size // rscale:
                scale = (args.process_size // rscale) / min(ori_width, ori_height)
                validation_image = validation_image.resize((int(scale * ori_width), int(scale * ori_height)))

            validation_image = validation_image.resize((validation_image.size[0] * rscale, validation_image.size[1] * rscale))
            validation_image = validation_image.resize((validation_image.size[0] // 8 * 8, validation_image.size[1] // 8 * 8))
            width, height = validation_image.size

            print(f'input size: {height}x{width}')

            lq = tensor_transforms(validation_image).unsqueeze(0).to(accelerator.device)
            ram_input = ram_transforms(lq)
            with torch.no_grad():
                ram_encoder_hidden_states = ram_model.generate_image_embeds(ram_input)

            for sample_idx in range(args.sample_times):
                os.makedirs(f'{args.output_dir}/sample{str(sample_idx).zfill(2)}/', exist_ok=True)

            for sample_idx in range(args.sample_times):
                with torch.autocast("cuda"):
                    image = pipeline(
                        prompt=None,
                        image=validation_image,
                        num_inference_steps=args.num_inference_steps,
                        generator=generator,
                        height=height,
                        width=width,
                        guidance_scale=args.guidance_scale,
                        conditioning_scale=args.conditioning_scale,
                        start_point=args.start_point,
                        ram_encoder_hidden_states=ram_encoder_hidden_states,
                        latent_tiled_size=args.latent_tiled_size,
                        latent_tiled_overlap=args.latent_tiled_overlap,
                        prompt_embeds=prompt_embeds,
                        negative_prompt_embeds=negative_prompt_embeds,
                        args=args,
                    ).images[0]

                if args.align_method == 'wavelet':
                    image = wavelet_color_fix(image, validation_image)
                elif args.align_method == 'adain':
                    image = adain_color_fix(image, validation_image)

                image = image.resize((ori_width * rscale, ori_height * rscale))

                # Strict selective mode (RefCOCO oracle bbox only): paste the model's output inside
                # the box onto a plain bicubic upsample of the raw input everywhere else, matching
                # how --use_bbox_loss_mask trained it (no supervision, so no claim of quality, outside
                # the box).
                box = scale_bbox_to_target(bbox, ori_width, ori_height, ori_width * rscale, ori_height * rscale)
                if box is not None:
                    x0, y0, x1, y1 = box
                    composed = raw_image.resize((ori_width * rscale, ori_height * rscale), Image.BICUBIC)
                    composed.paste(image.crop((x0, y0, x1, y1)), (x0, y0))
                    image = composed

                image.save(f'{args.output_dir}/sample{str(sample_idx).zfill(2)}/{sample_name}.png')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seesr_model_path", type=str, default=None)
    parser.add_argument("--ram_ft_path", type=str, default=None)
    parser.add_argument("--pretrained_model_path", type=str, default=None)
    parser.add_argument("--t5_proj_path", type=str, required=True, help="Path to t5_text_proj.pt saved by train_referring.py")

    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--answer", type=str, default=None, help="Referring-expression answer describing the region/object to enhance")
    parser.add_argument("--negative_prompt", type=str, default="dotted, noise, blur, lowres, smooth")

    parser.add_argument("--refcoco_root", type=str, default="/work/a28133781/datasets/RefCOCO")
    parser.add_argument("--refcoco_split", type=str, default="testA")
    parser.add_argument("--refcoco_index", type=int, default=None)

    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--guidance_scale", type=float, default=5.5)
    parser.add_argument("--conditioning_scale", type=float, default=1.0)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--process_size", type=int, default=512)
    parser.add_argument("--vae_decoder_tiled_size", type=int, default=224)
    parser.add_argument("--vae_encoder_tiled_size", type=int, default=1024)
    parser.add_argument("--latent_tiled_size", type=int, default=96)
    parser.add_argument("--latent_tiled_overlap", type=int, default=4)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sample_times", type=int, default=1)
    parser.add_argument("--align_method", type=str, choices=['wavelet', 'adain', 'nofix'], default='adain')
    parser.add_argument("--start_point", type=str, choices=['lr', 'noise'], default='lr')

    parser.add_argument("--wan_repo_path", type=str, default="/home/a28133781/work/super_resolution/Wan2.2")
    parser.add_argument("--wan_checkpoint_dir", type=str, default="models/Wan2.2")
    parser.add_argument("--t5_checkpoint", type=str, default="models_t5_umt5-xxl-enc-bf16.pth")
    parser.add_argument("--t5_tokenizer", type=str, default="google/umt5-xxl")
    parser.add_argument("--t5_text_len", type=int, default=512)
    parser.add_argument("--t5_dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--t5_cpu", action="store_true")

    args = parser.parse_args()
    main(args)
