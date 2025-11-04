

# src/gradcam.py
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model: nn.Module, target_layer: str):
        self.model = model
        self.model.eval()
        self.target_layer = dict(self.model.named_modules())[target_layer]

        self.gradients = None
        self.activations = None

        # hook forward
        self.target_layer.register_forward_hook(self._save_activation)
        # hook backward
        self.target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        """
        input_tensor: torch tensor of shape (1, 3, H, W)
        class_idx: target class index, if None uses predicted class
        """
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()

        loss = output[:, class_idx]
        self.model.zero_grad()
        loss.backward(retain_graph=True)

        grads = self.gradients  # [N, C, H, W]
        activs = self.activations  # [N, C, H, W]
        weights = grads.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activs).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # normalize 0-1
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

def overlay_cam(img: np.ndarray, cam: np.ndarray, alpha=0.5):
    """
    img: original image (H, W, 3) in RGB
    cam: gradcam heatmap (H, W)
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return overlay
