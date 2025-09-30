import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import Autoencoder
# 2. Set up Data Loading for Training and Testing
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset=train_dataset, batch_size=256, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=256, shuffle=False) # No need to shuffle test data

# 3. Instantiate Model, Loss Function, and Optimizer
model = torch.compile(Autoencoder(n_feature = 5).cuda(), dynamic=False)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. Training and Evaluation Loop
num_epochs = 100
import os

for epoch in range(num_epochs):
    # Training Phase
    model.train() # Sets the model to training mode
    train_loss = 0.0
    for data in train_loader:
        img, _ = data
        img = img.view(img.size(0), -1).cuda()

        # Forward pass, loss calculation, backward pass, and optimization
        output = model(img)
        loss = criterion(output, img)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * img.size(0)

    avg_train_loss = train_loss / len(train_loader.dataset)

    # Evaluation Phase
    model.eval() # Sets the model to evaluation mode
    test_loss = 0.0
    with torch.no_grad(): # Disables gradient computation
        for data in test_loader:
            img, _ = data
            img = img.view(img.size(0), -1).cuda()
            output = model(img)
            loss = criterion(output, img)
            test_loss += loss.item() * img.size(0)
    
    avg_test_loss = test_loss / len(test_loader.dataset)

    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}')
    # 5. Save the Trained Model
    torch.save(model.state_dict(), f'models/autoencoder_mnist_{epoch}.pth')
    print(f"Model saved to models/autoencoder_mnist_{epoch}.pth")