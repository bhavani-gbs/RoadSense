import torch

from models.multitask_detector import MultitaskDetector


def test_forward_pass():
    model = MultitaskDetector(num_classes=5, auth_dim=32, pretrained=False)
    images = [torch.rand(3, 224, 224)]
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]), "labels": torch.tensor([1]), "fake_flags": torch.tensor([0.0])}]
    model.train()
    losses, _ = model(images, targets)
    assert losses, "Losses dict should not be empty"


def test_inference_shapes():
    model = MultitaskDetector(num_classes=5, auth_dim=32, pretrained=False)
    model.eval()
    images = [torch.rand(3, 224, 224)]
    with torch.no_grad():
        detections, _ = model(images)
    assert isinstance(detections, list)
    if detections:
        assert "boxes" in detections[0]
