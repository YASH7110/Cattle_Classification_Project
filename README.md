🐮 Cattle Breed Classification using Deep Learning

🔗Model_weights Link :
https://drive.google.com/drive/folders/1FFscVK_R8rQ7-tsCfQqxliQv-oFC76Jw?usp=sharing

🔗PRESENTATION LINK :

https://drive.google.com/drive/folders/1T1JVxHpcdShqs-6aFwyKtAWm1sh6xo6D?usp=sharing

🔗Youtube Video_LINK :

https://youtu.be/9AmO0VD3s_A

🔗AUGMENTED DATASET LINK:

https://drive.google.com/drive/folders/1DVAsi09CAy6OCKbxcgbok6XXLBzOex8N?usp=sharing

🚀🦬🐃


Snapshots : 

![Picture 1](https://github.com/user-attachments/assets/ef9c137c-578c-4bee-bd29-35133ea2c77d)


![Picture 2](https://github.com/user-attachments/assets/c9d69a5c-cce7-4e32-9f12-b6f513267900)

<img width="503" height="421" alt="Screenshot 2025-11-04 at 7 37 46 PM" src="https://github.com/user-attachments/assets/f3fe299d-32e9-430f-bace-c78ff34307bb" />


A deep learning-based image classification project for 41 cattle breeds, using PyTorch, Transfer Learning, and Grad-CAM visualization.
📊 Project Status
Python 3.9+, PyTorch 2.x, License: MIT, Status: Completed
🧠 Overview
This project uses deep learning and transfer learning to identify and classify images of cattle breeds. It leverages MobileNetV3-Large-100 from the PyTorch TIMM library as a feature extractor and fine-tunes it for classification of 41 distinct cattle breeds.
🔁 Project Pipeline
1. Dataset extraction and split (split_dataset.py)
2. Model building (model.py)
3. Training loop (train.py)
4. Grad-CAM visualization (gradcam.py)
5. Database integration (database.py)
📂 Directory Structure
Cattle_Classification_Project/
├── data/
├── dataset/
├── outputs/
└── src/
🧩 Dataset
The dataset contains 41 breeds, including Alambadi, Amritmahal, Ayrshire, Brown_Swiss, Dangi, Gir, Guernsey, Hallikar, Hariana, Holstein_Friesian, Jersey, Kankrej, Mehsana, Murrah, Ongole, Rathi, Red_Sindhi, Sahiwal, Tharparkar, Toda, Vechur.
🏗️ Model Architecture
The model uses MobileNetV3-Large-100 pretrained on ImageNet with a custom classifier head:
Linear → BatchNorm → ReLU → Dropout → Linear
Optimizer: Adam, Loss: CrossEntropyLoss, Scheduler: ReduceLROnPlateau
📊 Results
Model Checkpoint: bst.pth
Backbone: MobileNetV3-Large-100
Image Size: 224×224
Batch Size: 16
Test Accuracy: 89.92%

Macro Avg Precision: 0.90 | Recall: 0.90 | F1-Score: 0.90
Weighted Avg Precision: 0.90 | Recall: 0.90 | F1-Score: 0.90

Top-performing breeds: Dangi, Jaffrabadi, Kasargod, Kangayam, Amritmahal, Bargur, Nili_Ravi, Umblachery
Moderate accuracy breeds: Hariana, Mehsana, Kankrej, Nagori, Rathi, Krishna_Valley
Challenging classes: Ayrshire, Gir, Holstein_Friesian, Sahiwal, Murrah
Insights:
- Achieved ~90% accuracy across 41 fine-grained breeds.
- Grad-CAM shows focus on head and horn regions.
- Confusion observed between visually similar breeds (Gir, Sahiwal).
🧑‍💻 Author
Yash Pratap Singh
India
GitHub: https://github.com/YASH7110
🪪 License
This project is licensed under the MIT License — free for research and educational use.

