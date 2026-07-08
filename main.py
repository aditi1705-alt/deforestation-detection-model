import torch
import os
import torch.nn as nn
from torchvision import models
import cv2

from percentage import calculate_deforestation

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

model=models.mobilenet_v2(pretrained=False)
model.classifier[1]=nn.Linear(model.last_channel,2)
model.load_state_dict(torch.load("model.pth",map_location=device))

model.to(device)
model.eval()

classes=['deforested','forested']
def predict_image(image_path):
    if not os.path.exists(image_path):
        print(f"SYSTEM ERROR:the path does not exist:{image_path}")
        return None
    print("Running prediction")

    img=cv2.imread(image_path)
    print("image path:",image_path)
    print("image loaded:",img is not None)

    if img is None:
        print(f"OPENCV ERROR: Found the file, but cv2.imread returned None.")
        print("This usually means the file is corrupted, empty, or 'Online Only'.")
        return None
    img=cv2.resize(img,(224,224))
    img=img/255.0

    img=torch.tensor(img).permute(2,0,1).float().unsqueeze(0)
    mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(device)
    std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(device)
    img=(img-mean)/std
    img=img.to(device)

    with torch.no_grad():
        output=model(img)

        probs=torch.softmax(output,dim=1)
        print("Probabilities:",probs)

        _, pred=torch.max(output,1)

    return classes[pred.item()]

image_path=r"C:\Users\Aditi Rao\OneDrive\Desktop\ai-project\test_image.jpeg"

result=predict_image(image_path)

percentage=calculate_deforestation(image_path,model,device)

print(f"Prediction: {result}")
print(f"Deforestation: {percentage:.2f}%")
