import torch
import torchvision
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
from torch import nn,optim

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform=transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])
train_data=datasets.ImageFolder('ai-dataset/train',transform=transform)
test_data=datasets.ImageFolder("ai-dataset/test",transform=transform)

train_loader=DataLoader(train_data,batch_size=8,shuffle=True)
test_loader=DataLoader(test_data,batch_size=8)
print("Classes:",train_data.classes)
print("Number of images:",len(train_data))

model=torchvision.models.mobilenet_v2(pretrained=True)

model.classifier[1]=nn.Linear(model.last_channel,2)
model=model.to(device)

criterion=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(),lr=0.001)

for epoch in range(15):
    running_loss=0.0
    for images,labels in train_loader:
        images,labels=images.to(device),labels.to(device)
        
        outputs=model(images)
        loss=criterion(outputs,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss+=loss.item()
    print(f"Epoch {epoch+1}, Loss: {running_loss:.4f}")
print("Training complete!")    
torch.save(model.state_dict(),"model.pth")

