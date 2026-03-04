from typing import Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
            A.HueSaturationValue(5, 10, 5, p=0.3),
            A.MotionBlur(p=0.2),
            A.GaussNoise(p=0.2),
            A.HorizontalFlip(p=0.2),
            A.Normalize(),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels", "fake_flags"]),
    )


def get_val_transforms(image_size: int) -> A.Compose:
    return A.Compose(
        [A.Resize(image_size, image_size), A.Normalize(), ToTensorV2()],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels", "fake_flags"]),
    )


def map_bboxes(bboxes, labels, fakes) -> Tuple[list, list, list]:
    # Albumentations expects bboxes as list[tuple]
    return bboxes, labels, fakes
