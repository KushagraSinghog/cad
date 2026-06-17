"""
Explainability utilities: Grad-CAM visualisation and single-image prediction.

Reproduces existing.ipynb cell 14 (gradcam_explain) and the
predict_single_image helper from existing.py.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from lung_cad import config as cfg
from lung_cad.data import get_transforms


def gradcam_explain(model, image_path, device=None):
    """Generate and display a Grad-CAM heatmap overlay.

    Uses model.features.denseblock4 as the target layer,
    matching existing.ipynb exactly.

    Parameters
    ----------
    model : nn.Module
        Trained DenseNet-121.
    image_path : str
        Path to a single CT scan image.
    device : torch.device, optional
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, transform_test, _ = get_transforms()

    model.eval()

    img = Image.open(image_path).convert("RGB")
    input_tensor = transform_test(img).unsqueeze(0).to(device)

    target_layers = [model.features.denseblock4]

    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(torch.argmax(model(input_tensor)).item())]

    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    rgb_image = np.array(img.resize((cfg.IMG_SIZE, cfg.IMG_SIZE))) / 255.0
    viz = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

    plt.figure(figsize=(6, 6))
    plt.imshow(viz)
    plt.axis("off")
    plt.title("model attention using grad cam")
    plt.show()


def predict_single_image(model, image_path, class_names, device=None):
    """Predict the class of a single image and return probabilities.

    Parameters
    ----------
    model : nn.Module
        Trained model in eval mode.
    image_path : str
        Path to an image file.
    class_names : list[str]
        Ordered class names (e.g. train_data.classes).
    device : torch.device, optional

    Returns
    -------
    dict
        {
            'prediction': 'class_name',
            'probabilities': {class1: prob, class2: prob, ...}
        }
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, inference_transform, _ = get_transforms()

    model.eval()
    img = Image.open(image_path).convert("RGB")
    img_tensor = inference_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        probs = probs.cpu().numpy()[0]

        prob_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        top_class = class_names[np.argmax(probs)]

    return {
        "prediction": top_class,
        "probabilities": prob_dict,
    }
