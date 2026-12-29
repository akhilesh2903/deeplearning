import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import time
import json

from model.cnn_model import FetalUltrasoundCNN

class ClsDataset(Dataset):
    def __init__(self, images_dir, transform=None):
        self.images_dir = Path(images_dir)
        self.transform = transform
        
        self.classes = ['normal', 'fgr', 'abnormal']
        self.samples = []
        for i, class_name in enumerate(self.classes):
            cls_img_dir = self.images_dir / class_name
            if not cls_img_dir.exists(): continue
            for img_path in cls_img_dir.glob('*.png'):
                self.samples.append((str(img_path), i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        
        tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return tf(img), label

def train_resnet_classifier(data_root="backend/prepared_data", epochs=10, batch_size=16, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Training ResNet Classifier on {device}")
    
    # Training dataset
    train_ds = ClsDataset(Path(data_root) / 'images' / 'train')
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    wrapper = FetalUltrasoundCNN(model_name='resnet50', device=device)
    model = wrapper.model
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    
    # Save target path (loads cleanly in cnn_model.py)
    ckpt_dir = Path('backend/model/checkpoint')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / 'best_model.pth' # Fixed generic name
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        t0 = time.time()
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            if (batch_idx + 1) % 20 == 0:
                print(f"Epoch {epoch} [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(train_loader)
        acc = correct / total * 100
        print(f"Epoch {epoch} completed. Avg Loss: {avg_loss:.4f} Acc: {acc:.2f}% ({time.time() - t0:.1f}s)")
    
    # Modify cnn_model.py behavior expects payload.
    print(f"Saving ResNet model to {best_ckpt}...")
    torch.save({
        'epoch': epochs,
        'state_dict': model.state_dict(),
        'val_accuracy': acc
    }, best_ckpt)
    print("Done!")

if __name__ == '__main__':
    train_resnet_classifier(epochs=5)
