import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split, DataLoader
import numpy as np
import json
import matplotlib.pyplot as plt
import os
import random

# Define Cutout class
class Cutout(object):
    def __init__(self, n_holes, length):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        h = img.size(1)
        w = img.size(2)
        mask = np.ones((h, w), np.float32)
        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            mask[y1: y2, x1: x2] = 0.
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask
        return img

# Define Mixup and CutMix helpers
def mixup_data(x, y, alpha=1.0, device='cpu'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2

def cutmix_data(x, y, alpha=1.0, device='cpu'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

# Define ModifiedAlexNet
class ModifiedAlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super(ModifiedAlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 2 * 2, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# Load and preprocess data
def load_data():
    transform_train_scratch = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    transform_train_augmented = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        Cutout(n_holes=1, length=16)
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    cifar10_trainset_full_scratch = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train_scratch)
    cifar10_trainset_full_augmented = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train_augmented)
    cifar10_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    train_size_cifar10 = int(0.8 * len(cifar10_trainset_full_scratch))
    val_size_cifar10 = len(cifar10_trainset_full_scratch) - train_size_cifar10
    cifar10_trainset_scratch, cifar10_valset_scratch = random_split(cifar10_trainset_full_scratch, [train_size_cifar10, val_size_cifar10])
    cifar10_trainset_augmented, cifar10_valset_augmented = random_split(cifar10_trainset_full_augmented, [train_size_cifar10, val_size_cifar10])

    cifar100_trainset_full_scratch = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train_scratch)
    cifar100_trainset_full_augmented = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform_train_augmented)
    cifar100_testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_test)

    train_size_cifar100 = int(0.8 * len(cifar100_trainset_full_scratch))
    val_size_cifar100 = len(cifar100_trainset_full_scratch) - train_size_cifar100
    cifar100_trainset_scratch, cifar100_valset_scratch = random_split(cifar100_trainset_full_scratch, [train_size_cifar100, val_size_cifar100])
    cifar100_trainset_augmented, cifar100_valset_augmented = random_split(cifar100_trainset_full_augmented, [train_size_cifar100, val_size_cifar100])

    batch_size = 128
    cifar10_trainloader_scratch = DataLoader(cifar10_trainset_scratch, batch_size=batch_size, shuffle=True, num_workers=2)
    cifar10_valloader_scratch = DataLoader(cifar10_valset_scratch, batch_size=batch_size, shuffle=False, num_workers=2)
    cifar10_trainloader_augmented = DataLoader(cifar10_trainset_augmented, batch_size=batch_size, shuffle=True, num_workers=2)
    cifar10_valloader_augmented = DataLoader(cifar10_valset_augmented, batch_size=batch_size, shuffle=False, num_workers=2)
    cifar10_testloader = DataLoader(cifar10_testset, batch_size=batch_size, shuffle=False, num_workers=2)

    cifar100_trainloader_scratch = DataLoader(cifar100_trainset_scratch, batch_size=batch_size, shuffle=True, num_workers=2)
    cifar100_valloader_scratch = DataLoader(cifar100_valset_scratch, batch_size=batch_size, shuffle=False, num_workers=2)
    cifar100_trainloader_augmented = DataLoader(cifar100_trainset_augmented, batch_size=batch_size, shuffle=True, num_workers=2)
    cifar100_valloader_augmented = DataLoader(cifar100_valset_augmented, batch_size=batch_size, shuffle=False, num_workers=2)
    cifar100_testloader = DataLoader(cifar100_testset, batch_size=batch_size, shuffle=False, num_workers=2)

    return (
        cifar10_trainloader_scratch, cifar10_valloader_scratch, cifar10_trainloader_augmented, cifar10_valloader_augmented, cifar10_testloader,
        cifar100_trainloader_scratch, cifar100_valloader_scratch, cifar100_trainloader_augmented, cifar100_valloader_augmented, cifar100_testloader
    )

# Training function (generic for scratch or augmented)
def train_model(model, trainloader, valloader, criterion, optimizer, num_epochs, device, is_augmented=False, print_every=1):
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        for data in trainloader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            if is_augmented:
                r = random.random()
                if r < 0.5:
                    inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, alpha=1.0, device=device)
                else:
                    inputs, targets_a, targets_b, lam = cutmix_data(inputs, labels, alpha=1.0, device=device)
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (lam * (predicted == targets_a).sum().item() + (1 - lam) * (predicted == targets_b).sum().item())
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        epoch_train_loss = running_loss / len(trainloader)
        epoch_train_accuracy = 100 * correct_predictions / total_samples
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_accuracy)

        # Validation
        model.eval()
        validation_loss = 0.0
        correct_predictions_val = 0
        total_samples_val = 0
        with torch.no_grad():
            for data in valloader:
                images, labels = data
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                validation_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples_val += labels.size(0)
                correct_predictions_val += (predicted == labels).sum().item()
        epoch_val_loss = validation_loss / len(valloader)
        epoch_val_accuracy = 100 * correct_predictions_val / total_samples_val
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_accuracy)

        if (epoch + 1) % print_every == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {epoch_train_loss:.3f}, Train Acc: {epoch_train_accuracy:.2f}% - Val Loss: {epoch_val_loss:.3f}, Val Acc: {epoch_val_accuracy:.2f}%')

    return train_losses, train_accuracies, val_losses, val_accuracies

# Evaluation function
def evaluate_model(model, testloader, criterion, device):
    model.eval()
    test_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
    test_loss /= len(testloader)
    test_accuracy = 100 * correct_predictions / total_samples
    return test_loss, test_accuracy

# Main execution
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    (
        cifar10_trainloader_scratch, cifar10_valloader_scratch, cifar10_trainloader_augmented, cifar10_valloader_augmented, cifar10_testloader,
        cifar100_trainloader_scratch, cifar100_valloader_scratch, cifar100_trainloader_augmented, cifar100_valloader_augmented, cifar100_testloader
    ) = load_data()

    num_classes_cifar10 = 10
    num_classes_cifar100 = 100
    criterion = nn.CrossEntropyLoss()

    # Train CIFAR-10 scratch
    model_cifar10_scratch = ModifiedAlexNet(num_classes=num_classes_cifar10).to(device)
    optimizer = optim.SGD(model_cifar10_scratch.parameters(), lr=0.01, momentum=0.9)
    print("Training CIFAR-10 Scratch")
    metrics_cifar10_scratch = train_model(model_cifar10_scratch, cifar10_trainloader_scratch, cifar10_valloader_scratch, criterion, optimizer, 30, device, is_augmented=False)
    test_loss, test_acc = evaluate_model(model_cifar10_scratch, cifar10_testloader, criterion, device)
    print(f"CIFAR-10 Scratch Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.2f}%")
    torch.save(model_cifar10_scratch.state_dict(), 'model_cifar10_scratch.pth')
    with open('metrics_cifar10_scratch.json', 'w') as f:
        json.dump({'train_losses': metrics_cifar10_scratch[0], 'train_accuracies': metrics_cifar10_scratch[1], 'val_losses': metrics_cifar10_scratch[2], 'val_accuracies': metrics_cifar10_scratch[3]}, f)

    # Train CIFAR-10 augmented
    model_cifar10_aug = ModifiedAlexNet(num_classes=num_classes_cifar10).to(device)
    optimizer = optim.SGD(model_cifar10_aug.parameters(), lr=0.01, momentum=0.9)
    print("Training CIFAR-10 Augmented")
    metrics_cifar10_aug = train_model(model_cifar10_aug, cifar10_trainloader_augmented, cifar10_valloader_augmented, criterion, optimizer, 30, device, is_augmented=True)
    test_loss, test_acc = evaluate_model(model_cifar10_aug, cifar10_testloader, criterion, device)
    print(f"CIFAR-10 Augmented Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.2f}%")
    torch.save(model_cifar10_aug.state_dict(), 'model_cifar10_aug.pth')
    with open('metrics_cifar10_aug.json', 'w') as f:
        json.dump({'train_losses': metrics_cifar10_aug[0], 'train_accuracies': metrics_cifar10_aug[1], 'val_losses': metrics_cifar10_aug[2], 'val_accuracies': metrics_cifar10_aug[3]}, f)

    # Train CIFAR-100 scratch
    model_cifar100_scratch = ModifiedAlexNet(num_classes=num_classes_cifar100).to(device)
    optimizer = optim.SGD(model_cifar100_scratch.parameters(), lr=0.01, momentum=0.9)
    print("Training CIFAR-100 Scratch")
    metrics_cifar100_scratch = train_model(model_cifar100_scratch, cifar100_trainloader_scratch, cifar100_valloader_scratch, criterion, optimizer, 100, device, is_augmented=False, print_every=10)
    test_loss, test_acc = evaluate_model(model_cifar100_scratch, cifar100_testloader, criterion, device)
    print(f"CIFAR-100 Scratch Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.2f}%")
    torch.save(model_cifar100_scratch.state_dict(), 'model_cifar100_scratch.pth')
    with open('metrics_cifar100_scratch.json', 'w') as f:
        json.dump({'train_losses': metrics_cifar100_scratch[0], 'train_accuracies': metrics_cifar100_scratch[1], 'val_losses': metrics_cifar100_scratch[2], 'val_accuracies': metrics_cifar100_scratch[3]}, f)

    # Train CIFAR-100 augmented
    model_cifar100_aug = ModifiedAlexNet(num_classes=num_classes_cifar100).to(device)
    optimizer = optim.SGD(model_cifar100_aug.parameters(), lr=0.01, momentum=0.9)
    print("Training CIFAR-100 Augmented")
    metrics_cifar100_aug = train_model(model_cifar100_aug, cifar100_trainloader_augmented, cifar100_valloader_augmented, criterion, optimizer, 100, device, is_augmented=True, print_every=10)
    test_loss, test_acc = evaluate_model(model_cifar100_aug, cifar100_testloader, criterion, device)
    print(f"CIFAR-100 Augmented Test Loss: {test_loss:.3f}, Test Acc: {test_acc:.2f}%")
    torch.save(model_cifar100_aug.state_dict(), 'model_cifar100_aug.pth')
    with open('metrics_cifar100_aug.json', 'w') as f:
        json.dump({'train_losses': metrics_cifar100_aug[0], 'train_accuracies': metrics_cifar100_aug[1], 'val_losses': metrics_cifar100_aug[2], 'val_accuracies': metrics_cifar100_aug[3]}, f)

    # After each evaluate_model call in main.py, e.g., for CIFAR-10 scratch:
    test_metrics = {'test_loss': test_loss, 'test_accuracy': test_acc}
    with open('test_metrics_cifar10_scratch.json', 'w') as f:
        json.dump(test_metrics, f)