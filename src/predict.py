

# src/predict.py
import argparse, torch, os, numpy as np
from PIL import Image
from torchvision import transforms, datasets
from src.model import build_model, DEVICE
from pathlib import Path
import cv2
import base64

from src.gradcam import GradCAM, overlay_cam

# --- Gemini ---
import google.generativeai as genai
genai.configure(api_key=os.getenv("AIzaSyC2qwFx93E5u3NH5JRip7qqYlJaLcIdtx4"))

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(img_path, img_size=224):
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = Image.open(img_path).convert("RGB")
    return tf(img).unsqueeze(0), img

# -----------------------------
# Gemini Info (English + Hindi)
# -----------------------------
def get_gemini_info(cattle_breed: str):
    try:
        model = genai.GenerativeModel("gemini-1.5-flash")

        # English
        prompt_en = f"""
        Provide a concise overview of the cattle breed '{cattle_breed}'.
        Include:
        - Origin/region
        - Physical & special characteristics
        - Milk production (fat %, yield)
        - Cultural or agricultural importance.
        Keep it under 120 words.
        """
        resp_en = model.generate_content(prompt_en)

        # Hindi
        prompt_hi = f"""
        गाय की नस्ल '{cattle_breed}' का संक्षिप्त विवरण दीजिए।
        इसमें शामिल करें:
        - उत्पत्ति/क्षेत्र
        - विशेष शारीरिक गुण
        - दूध उत्पादन (वसा %, उत्पादन मात्रा)
        - सांस्कृतिक या कृषि महत्व
        120 शब्दों के अंदर रखें।
        """
        resp_hi = model.generate_content(prompt_hi)

        return {
            "en": resp_en.text.strip() if resp_en else "No English info",
            "hi": resp_hi.text.strip() if resp_hi else "कोई हिंदी जानकारी उपलब्ध नहीं"
        }

    except Exception as e:
        return {"en": f"Gemini error: {e}", "hi": "Gemini API त्रुटि"}

# -----------------------------
# Predict + GradCAM
# -----------------------------
def predict(image, checkpoint="outputs/best.pth", img_size=224, backbone="mobilenetv3_large_100", topk=5):
    device = DEVICE

    # Load classes
    ds = datasets.ImageFolder("dataset/train", transform=transforms.ToTensor())
    classes = ds.classes

    # Load model
    model = build_model(name=backbone, num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    # Preprocess input
    input_t, orig = preprocess(image, img_size)
    input_t = input_t.to(device)

    # Forward pass
    with torch.no_grad():
        logits = model(input_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    # Get top-k
    topk_idx = np.argsort(probs)[::-1][:topk]
    results = [(classes[i], float(probs[i])) for i in topk_idx]

    pred_idx = topk_idx[0]
    pred_class = classes[pred_idx]

    # GradCAM
    target_layer = "backbone.blocks.6"   # MobileNetV3
    cam_extractor = GradCAM(model, target_layer=target_layer)
    cam = cam_extractor.generate(input_t, class_idx=pred_idx)
    cam_resized = cv2.resize(cam, (orig.size[0], orig.size[1]))
    overlay = overlay_cam(np.array(orig), cam_resized)

    out_path = Path("outputs") / f"gradcam_{Path(image).stem}.jpg"
    Image.fromarray(overlay).save(out_path)

    # Convert GradCAM to base64
    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    gradcam_b64 = base64.b64encode(buffer).decode("utf-8")

    # Gemini Info (EN + HI)
    breed_info = get_gemini_info(pred_class)

    return {
        "predicted_class": pred_class,
        "confidence": float(probs[pred_idx]),
        "top3": results[:3],
        "breed_info": breed_info,
        "gradcam": gradcam_b64
    }

# -----------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--checkpoint", default="outputs/best.pth")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--backbone", default="mobilenetv3_large_100")
    p.add_argument("--topk", type=int, default=5)
    args = p.parse_args()

    out = predict(args.image, checkpoint=args.checkpoint, img_size=args.img_size, backbone=args.backbone, topk=args.topk)
    print(out)


# # src/predict.py
# import argparse, torch, numpy as np
# from PIL import Image
# from torchvision import transforms, datasets
# from src.model import build_model, DEVICE
# from pathlib import Path
# import cv2
# import base64
# from src.gradcam import GradCAM, overlay_cam

# # -----------------------------
# # Preprocessing
# # -----------------------------
# def preprocess(img_path, img_size=224):
#     tf = transforms.Compose([
#         transforms.Resize((img_size, img_size)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
#     ])
#     img = Image.open(img_path).convert("RGB")
#     return tf(img).unsqueeze(0), img

# # -----------------------------
# # Predict + GradCAM
# # -----------------------------
# def predict(image, checkpoint="outputs/best.pth", img_size=224, backbone="mobilenetv3_large_100", topk=5):
#     device = DEVICE

#     # Load classes
#     ds = datasets.ImageFolder("dataset/train", transform=transforms.ToTensor())
#     classes = ds.classes

#     # Load model
#     model = build_model(name=backbone, num_classes=len(classes)).to(device)
#     model.load_state_dict(torch.load(checkpoint, map_location=device))
#     model.eval()

#     # Preprocess input
#     input_t, orig = preprocess(image, img_size)
#     input_t = input_t.to(device)

#     # Forward pass
#     with torch.no_grad():
#         logits = model(input_t)
#         probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

#     # Get top-k
#     topk_idx = np.argsort(probs)[::-1][:topk]
#     results = [(classes[i], float(probs[i])) for i in topk_idx]

#     pred_idx = topk_idx[0]
#     pred_class = classes[pred_idx]

#     # GradCAM
#     target_layer = "backbone.blocks.6"   # MobileNetV3
#     cam_extractor = GradCAM(model, target_layer=target_layer)
#     cam = cam_extractor.generate(input_t, class_idx=pred_idx)
#     cam_resized = cv2.resize(cam, (orig.size[0], orig.size[1]))
#     overlay = overlay_cam(np.array(orig), cam_resized)

#     out_path = Path("outputs") / f"gradcam_{Path(image).stem}.jpg"
#     Image.fromarray(overlay).save(out_path)

#     # Convert GradCAM to base64
#     _, buffer = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
#     gradcam_b64 = base64.b64encode(buffer).decode("utf-8")

#     return {
#         "predicted_class": pred_class,
#         "confidence": float(probs[pred_idx]),
#         "top3": results[:3],
#         "gradcam": gradcam_b64
#     }

# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--image", required=True)
#     p.add_argument("--checkpoint", default="outputs/best.pth")
#     p.add_argument("--img-size", type=int, default=224)
#     p.add_argument("--backbone", default="mobilenetv3_large_100")
#     p.add_argument("--topk", type=int, default=5)
#     args = p.parse_args()

#     out = predict(args.image, checkpoint=args.checkpoint, img_size=args.img_size, backbone=args.backbone, topk=args.topk)
#     print(out)


# # src/predict.py
# import argparse, torch, os, numpy as np
# from PIL import Image
# from torchvision import transforms, datasets
# from src.model import build_model, DEVICE
# from pathlib import Path
# import cv2
# import base64

# from src.gradcam import GradCAM, overlay_cam
# from src.database import SessionLocal, Breed  # ✅ import database

# # --- Gemini ---
# import google.generativeai as genai
# genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


# # -----------------------------
# # Preprocessing
# # -----------------------------
# def preprocess(img_path, img_size=224):
#     tf = transforms.Compose([
#         transforms.Resize((img_size, img_size)),
#         transforms.ToTensor(),
#         transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
#     ])
#     img = Image.open(img_path).convert("RGB")
#     return tf(img).unsqueeze(0), img


# # -----------------------------
# # Gemini Info (fallback)
# # -----------------------------
# def get_gemini_info(cattle_breed: str):
#     try:
#         model = genai.GenerativeModel("gemini-1.5-flash")

#         prompt_en = f"""
#         Provide a concise overview of the cattle breed '{cattle_breed}'.
#         Include:
#         - Origin/region
#         - Physical & special characteristics
#         - Milk production (fat %, yield)
#         - Cultural or agricultural importance.
#         Keep it under 120 words.
#         """
#         resp_en = model.generate_content(prompt_en)

#         prompt_hi = f"""
#         गाय की नस्ल '{cattle_breed}' का संक्षिप्त विवरण दीजिए।
#         इसमें शामिल करें:
#         - उत्पत्ति/क्षेत्र
#         - विशेष शारीरिक गुण
#         - दूध उत्पादन (वसा %, उत्पादन मात्रा)
#         - सांस्कृतिक या कृषि महत्व
#         120 शब्दों के अंदर रखें।
#         """
#         resp_hi = model.generate_content(prompt_hi)

#         return {
#             "en": resp_en.text.strip() if resp_en else "No English info",
#             "hi": resp_hi.text.strip() if resp_hi else "कोई हिंदी जानकारी उपलब्ध नहीं"
#         }

#     except Exception as e:
#         return {"en": f"Gemini error: {e}", "hi": "Gemini API त्रुटि"}


# # -----------------------------
# # Breed Info: DB first, then Gemini fallback
# # -----------------------------
# def get_breed_info(pred_class: str):
#     session = SessionLocal()
#     try:
#         breed = session.query(Breed).filter(Breed.name == pred_class).first()
#         if breed:
#             return {
#                 "en": breed.en_description or "No English info in DB",
#                 "hi": breed.hi_description or "कोई हिंदी जानकारी उपलब्ध नहीं"
#             }
#         else:
#             return get_gemini_info(pred_class)
#     finally:
#         session.close()


# # -----------------------------
# # Predict + GradCAM
# # -----------------------------
# def predict(image, checkpoint="outputs/best.pth", img_size=224, backbone="mobilenetv3_large_100", topk=5):
#     device = DEVICE

#     # Load classes
#     ds = datasets.ImageFolder("dataset/train", transform=transforms.ToTensor())
#     classes = ds.classes

#     # Load model
#     model = build_model(name=backbone, num_classes=len(classes)).to(device)
#     model.load_state_dict(torch.load(checkpoint, map_location=device))
#     model.eval()

#     # Preprocess input
#     input_t, orig = preprocess(image, img_size)
#     input_t = input_t.to(device)

#     # Forward pass
#     with torch.no_grad():
#         logits = model(input_t)
#         probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

#     # Get top-k
#     topk_idx = np.argsort(probs)[::-1][:topk]
#     results = [(classes[i], float(probs[i])) for i in topk_idx]

#     pred_idx = topk_idx[0]
#     pred_class = classes[pred_idx]

#     # GradCAM
#     target_layer = "backbone.blocks.6"
#     cam_extractor = GradCAM(model, target_layer=target_layer)
#     cam = cam_extractor.generate(input_t, class_idx=pred_idx)
#     cam_resized = cv2.resize(cam, (orig.size[0], orig.size[1]))
#     overlay = overlay_cam(np.array(orig), cam_resized)

#     out_path = Path("outputs") / f"gradcam_{Path(image).stem}.jpg"
#     Image.fromarray(overlay).save(out_path)

#     # Convert GradCAM to base64
#     _, buffer = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
#     gradcam_b64 = base64.b64encode(buffer).decode("utf-8")

#     # ✅ Get breed info (DB → Gemini fallback)
#     breed_info = get_breed_info(pred_class)

#     return {
#         "predicted_class": pred_class,
#         "confidence": float(probs[pred_idx]),
#         "top3": results[:3],
#         "breed_info": breed_info,
#         "gradcam": gradcam_b64
#     }


# # -----------------------------
# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--image", required=True)
#     p.add_argument("--checkpoint", default="/Users/yashpratapsingh/Desktop/Cattle_classification/outputs/best.pth")
#     p.add_argument("--img-size", type=int, default=224)
#     p.add_argument("--backbone", default="mobilenetv3_large_100")
#     p.add_argument("--topk", type=int, default=5)
#     args = p.parse_args()

#     out = predict(args.image, checkpoint=args.checkpoint, img_size=args.img_size, backbone=args.backbone, topk=args.topk)
#     print(out)
