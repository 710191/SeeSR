import glob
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
    """Single (image, question, answer) sample, e.g. for inference or a fixed validation image."""
    ds = load_refcoco_split(refcoco_root, split)
    row = ds[index]
    image = row["image"].convert("RGB")
    question = row.get("question", "")
    answer = get_answer_text(row)
    file_name = row.get("file_name", f"sample_{index}")
    return image, question, answer, file_name


class RefCOCOAnswerDataset(data.Dataset):
    """RefCOCO (image, answer) pairs for SeeSR referring training.

    Mirrors PairedCaptionDataset's output contract (pixel_values /
    conditioning_pixel_values / ram_values) but the caption comes from the
    RefCOCO referring-expression `answer` field instead of a saved tag file.
    RefCOCO only ships the original image, not a paired LR image, so the LQ
    input is synthesized on the fly with a bicubic down/up-sample. RefCOCO's
    bounding boxes are not used.
    """

    def __init__(
        self,
        refcoco_root,
        split,
        resolution=512,
        upscale=4,
        null_text_ratio=0.5,
        max_samples=None,
    ):
        super().__init__()
        self.ds = load_refcoco_split(refcoco_root, split)
        if max_samples is not None:
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))

        self.resolution = resolution
        self.low_res_size = max(1, resolution // upscale)
        self.null_text_ratio = null_text_ratio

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

        gt_img = row["image"].convert("RGB").resize((self.resolution, self.resolution), Image.LANCZOS)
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

        return example
