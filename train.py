import torch
from torch.utils.data import DataLoader
from src.model import SiameseNetwork, ContrastiveLoss
from src.dataset import SignatureDataset
import os

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATASET_PATH = "./data/" 
MODEL_SAVE_PATH = "./models/siamese_signature_model.pth"
EPOCHS = 20
BATCH_SIZE = 16

def train():
    # Ensure models directory exists
    os.makedirs("./models", exist_ok=True)

    # Initialize Dataset and Loader
    dataset = SignatureDataset(DATASET_PATH)
    dataloader = DataLoader(dataset, shuffle=True, batch_size=BATCH_SIZE)

    # Initialize Model, Loss, and Optimizer
    model = SiameseNetwork().to(DEVICE)
    criterion = ContrastiveLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    print(f"Starting training on {DEVICE}...")
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0
        for img0, img1, label in dataloader:
            img0, img1, label = img0.to(DEVICE), img1.to(DEVICE), label.to(DEVICE)
            
            optimizer.zero_grad()
            output1, output2 = model(img0, img1)
            loss = criterion(output1, output2, label)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(dataloader):.4f}")

    # Save the trained weights
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Training complete. Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()