# src/evaluate.py
import os, argparse
import torch
from dataset import get_dataloaders
from model import build_model, DEVICE
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def evaluate(checkpoint="outputs/best.pth", img_size=224, batch_size=16):
    device = DEVICE
    train_loader, val_loader, test_loader, classes = get_dataloaders(img_size=img_size, batch_size=batch_size)
    model = build_model(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean() * 100
    print("Test accuracy: %.2f%%" % acc)
    print("Classification report:")
    print(classification_report(all_labels, all_preds, target_names=classes))
    return acc

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="outputs/best.pth")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    evaluate(checkpoint=args.checkpoint, img_size=args.img_size, batch_size=args.batch_size)
