import random

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils import data as data
from torchvision import transforms

from .refcoco_dataset import load_refcoco_split


class RefCOCOSeeSRDataset(data.Dataset):
    """RefCOCO images adapted to train_seesr.py's original PairedCaptionDataset contract.

    Unlike RefCOCOAnswerDataset (used for the T5-referring experiments), the text condition
    here is a RAM-generated tag fed through the original CLIP tokenizer/text_encoder - the same
    mechanism train_seesr.py uses - computed on the fly from the synthesized LQ image and cached,
    since RefCOCO ships images but not precomputed tag files. RefCOCO's answer/question/bbox
    fields are not used at all: this dataset is only a convenient RGB image source for
    fine-tuning the original SeeSR recipe, not for referring conditioning.
    """

    def __init__(
        self,
        refcoco_root,
        split,
        tokenizer,
        ram_model,
        ram_device,
        resolution=512,
        upscale=4,
        null_text_ratio=0.5,
        max_samples=None,
    ):
        super().__init__()
        self.ds = load_refcoco_split(refcoco_root, split)
        if max_samples is not None:
            self.ds = self.ds.select(range(min(max_samples, len(self.ds))))

        self.tokenizer = tokenizer
        self.ram_model = ram_model
        self.ram_device = ram_device
        self.resolution = resolution
        self.low_res_size = max(1, resolution // upscale)
        self.null_text_ratio = null_text_ratio
        self._tag_cache = {}

        self.img_preproc = transforms.Compose([
            transforms.ToTensor(),
        ])

        ram_mean = [0.485, 0.456, 0.406]
        ram_std = [0.229, 0.224, 0.225]
        self.ram_normalize = transforms.Normalize(mean=ram_mean, std=ram_std)

    def __len__(self):
        return len(self.ds)

    def tokenize_caption(self, caption=""):
        inputs = self.tokenizer(
            caption, max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    @torch.no_grad()
    def get_tag(self, index, ram_values):
        # Cached per index: the image (and therefore its tag) never changes across epochs.
        if index in self._tag_cache:
            return self._tag_cache[index]
        from ram import inference_ram

        ram_dtype = next(self.ram_model.parameters()).dtype
        ram_input = ram_values.unsqueeze(0).to(self.ram_device, dtype=ram_dtype)
        res = inference_ram(ram_input, self.ram_model)
        tag = res[0]
        self._tag_cache[index] = tag
        return tag

    def __getitem__(self, index):
        row = self.ds[index]

        gt_img = row["image"].convert("RGB").resize((self.resolution, self.resolution), Image.LANCZOS)
        gt_img = self.img_preproc(gt_img)

        lq_img = F.interpolate(gt_img.unsqueeze(0), size=(self.low_res_size, self.low_res_size), mode="bicubic", align_corners=False)
        lq_img = F.interpolate(lq_img, size=(self.resolution, self.resolution), mode="bicubic", align_corners=False)
        lq_img = lq_img.clamp(0.0, 1.0).squeeze(0)

        ram_values = F.interpolate(lq_img.unsqueeze(0), size=(384, 384), mode="bicubic").clamp(0.0, 1.0).squeeze(0)
        ram_values = self.ram_normalize(ram_values)

        if random.random() < self.null_text_ratio:
            tag = ""
        else:
            tag = self.get_tag(index, ram_values)

        example = dict()
        example["conditioning_pixel_values"] = lq_img
        example["pixel_values"] = gt_img * 2.0 - 1.0
        example["input_ids"] = self.tokenize_caption(caption=tag).squeeze(0)
        example["ram_values"] = ram_values

        return example
