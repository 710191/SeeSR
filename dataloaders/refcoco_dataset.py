import glob
import math
import os
import random

import torch
import torch.nn.functional as F
from datasets import Dataset, concatenate_datasets
from PIL import Image
from torch.utils import data as data
from torchvision import transforms


def find_refcoco_arrow_shards(refcoco_root, split):
    # Two patterns, not one glob with a bare `{split}*` suffix: "test*" would also
    # match "testA"/"testB" shards and silently mix splits together.
    single_shard = os.path.join(refcoco_root, "**", f"ref_coco-{split}.arrow")
    multi_shard = os.path.join(refcoco_root, "**", f"ref_coco-{split}-[0-9]*-of-[0-9]*.arrow")
    shards = sorted(set(glob.glob(single_shard, recursive=True)) | set(glob.glob(multi_shard, recursive=True)))
    if len(shards) == 0:
        raise FileNotFoundError(f"No RefCOCO Arrow shards found for split '{split}' under {refcoco_root}")
    return shards


def load_refcoco_split(refcoco_root, split):
    shards = find_refcoco_arrow_shards(refcoco_root, split)
    return concatenate_datasets([Dataset.from_file(path) for path in shards])


def get_answer_text(row):
    answers = row.get("answer", [])
    if isinstance(answers, list) and len(answers) > 0:
        return answers[0]
    return row.get("question", "")


def load_refcoco_sample(refcoco_root, split, index):
    """Single (image, question, answer, bbox) sample, e.g. for inference or a fixed validation
    image. bbox is RefCOCO's raw [x, y, w, h] in original-image pixel coordinates, or None."""
    ds = load_refcoco_split(refcoco_root, split)
    row = ds[index]
    image = row["image"].convert("RGB")
    question = row.get("question", "")
    answer = get_answer_text(row)
    bbox = row.get("bbox")
    file_name = row.get("file_name", f"sample_{index}")
    return image, question, answer, bbox, file_name


def scale_bbox_to_target(bbox, orig_width, orig_height, target_width, target_height):
    """RefCOCO bbox ([x, y, w, h] in original-image pixel coords) -> (x0, y0, x1, y1) integer
    pixel coords on a target_width x target_height canvas, using independent x/y scale factors
    (matches a non-aspect-preserving resize of the source image to that canvas size). Returns
    None if bbox is missing or degenerate - callers should treat that as "no box available".
    """
    if bbox is None or len(bbox) < 4 or orig_width <= 0 or orig_height <= 0:
        return None
    x, y, bw, bh = bbox[:4]
    scale_x = target_width / orig_width
    scale_y = target_height / orig_height
    x0 = int(max(0, math.floor(x * scale_x)))
    y0 = int(max(0, math.floor(y * scale_y)))
    x1 = int(min(target_width, math.ceil((x + bw) * scale_x)))
    y1 = int(min(target_height, math.ceil((y + bh) * scale_y)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def build_bbox_mask(bbox, orig_width, orig_height, target_width, target_height):
    """scale_bbox_to_target(...), rendered as a (1, target_height, target_width) binary mask.
    Falls back to an all-ones mask (whole image) when no box is available.
    """
    mask = torch.zeros((1, target_height, target_width), dtype=torch.float32)
    box = scale_bbox_to_target(bbox, orig_width, orig_height, target_width, target_height)
    if box is None:
        mask.fill_(1.0)
        return mask
    x0, y0, x1, y1 = box
    mask[:, y0:y1, x0:x1] = 1.0
    return mask


class RefCOCOAnswerDataset(data.Dataset):
    """RefCOCO (image, answer) pairs for SeeSR referring training.

    Mirrors PairedCaptionDataset's output contract (pixel_values /
    conditioning_pixel_values / ram_values) but the caption comes from the
    RefCOCO referring-expression `answer` field instead of a saved tag file.
    RefCOCO only ships the original image, not a paired LR image, so the LQ
    input is synthesized on the fly with a bicubic down/up-sample. RefCOCO's
    bounding boxes are only used when include_bbox_mask=True (oracle
    strict-selective-mode experiments): the box comes straight from RefCOCO's
    human annotation for that specific expression, not from any learned
    grounding, so it's a stand-in for "what a perfect grounder would output",
    not something the model itself predicts.
    """

    def __init__(
        self,
        refcoco_root,
        split,
        resolution=512,
        upscale=4,
        null_text_ratio=0.5,
        max_samples=None,
        include_bbox_mask=False,
    ):
        super().__init__()
        self.ds = load_refcoco_split(refcoco_root, split)
        if max_samples is not None:
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))

        self.resolution = resolution
        self.low_res_size = max(1, resolution // upscale)
        self.null_text_ratio = null_text_ratio
        self.include_bbox_mask = include_bbox_mask

        self.img_preproc = transforms.Compose([
            transforms.ToTensor(),
        ])

        ram_mean = [0.485, 0.456, 0.406]
        ram_std = [0.229, 0.224, 0.225]
        self.ram_normalize = transforms.Normalize(mean=ram_mean, std=ram_std)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        row = self.ds[index]

        orig_image = row["image"].convert("RGB")
        orig_width, orig_height = orig_image.size
        gt_img = orig_image.resize((self.resolution, self.resolution), Image.LANCZOS)
        gt_img = self.img_preproc(gt_img)

        lq_img = F.interpolate(gt_img.unsqueeze(0), size=(self.low_res_size, self.low_res_size), mode="bicubic", align_corners=False)
        lq_img = F.interpolate(lq_img, size=(self.resolution, self.resolution), mode="bicubic", align_corners=False)
        lq_img = lq_img.clamp(0.0, 1.0).squeeze(0)

        if random.random() < self.null_text_ratio:
            answer_text = ""
        else:
            answer_text = get_answer_text(row)

        example = dict()
        example["conditioning_pixel_values"] = lq_img
        example["pixel_values"] = gt_img * 2.0 - 1.0
        example["answer_text"] = answer_text

        ram_values = F.interpolate(lq_img.unsqueeze(0), size=(384, 384), mode="bicubic")
        ram_values = ram_values.clamp(0.0, 1.0)
        example["ram_values"] = self.ram_normalize(ram_values.squeeze(0))

        if self.include_bbox_mask:
            example["target_mask"] = build_bbox_mask(row.get("bbox"), orig_width, orig_height, self.resolution, self.resolution)

        return example
