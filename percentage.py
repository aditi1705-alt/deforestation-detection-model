import cv2
import torch

def calculate_deforestation(image_path,model,device):
    model.eval()
    img=cv2.imread(image_path)
    img=cv2.resize(img,(224,224))

    h,w,_=img.shape
    patch_size=64

    total=0
    deforested=0

    for i in range(0,h,patch_size):
        for j in range(0,w,patch_size):
            patch=img[i:i+patch_size,j:j+patch_size]
            if patch.shape[0]!=patch_size or patch.shape[1]!=patch_size:
                continue

            patch=cv2.resize(patch,(224,224))
            patch=patch/255.0

            patch=torch.tensor(patch).permute(2,0,1).float().unsqueeze(0)
            patch=patch.to(device)
            mean=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(device)
            std=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(device)
            patch=(patch-mean)/std

            output=model(patch)
            _, pred=torch.max(output,1)

            total+=1

            if pred.item()==0:
                deforested+=1
            print(pred.item())

    percentage=(deforested/total)*100
    return percentage