"""
Training loop and validation evaluation.

Training logic, loss/optimizer/scheduler setup, and checkpoint
saving are reproduced .
"""

import torch
import torch.nn as nn
import torch.optim as optim

from lung_cad import config as cfg


# Loss, Optimiser and Scheduler 

def get_criterion(device=None):
    """CrossEntropyLoss with class weights [0.79, 1.33, 1.04, 0.99]."""
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_weights = torch.tensor(cfg.CLASS_WEIGHTS, dtype=torch.float32).to(device)
    return nn.CrossEntropyLoss(weight=class_weights)


def get_optimizer(model):
    """Adam optimiser with lr=1e-4."""
    
    return optim.Adam(model.parameters(), lr=cfg.LR)


def get_scheduler(optimizer):
    """ReduceLROnPlateau(mode='min', factor=0.3, patience=2)."""
    
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=cfg.SCHEDULER_MODE,
        factor=cfg.SCHEDULER_FACTOR,
        patience=cfg.SCHEDULER_PATIENCE,
    )


# One-epoch helpers 

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run a single training epoch.

    Returns:
    
        avg_loss : float
        accuracy : float   
    """
    
    model.train()
    train_loss = 0.0
    train_total = 0.0
    train_correct = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (preds == labels).sum().item()

    avg_loss = train_loss / len(loader)
    accuracy = 100 * train_correct / train_total
    return avg_loss, accuracy


def evaluate_val(model, loader, criterion, device):
    """Run validation evaluation (no gradient).

    Returns:
    
        avg_loss : float
        accuracy : float   
    """
    
    model.eval()
    val_correct = 0.0
    val_total = 0.0
    val_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    avg_loss = val_loss / len(loader)
    accuracy = 100 * val_correct / val_total
    return avg_loss, accuracy


# Full Training Function

def train(model, train_loader, val_loader, criterion, optimizer, scheduler,
          num_epochs=None, checkpoint_path=None, device=None):
    """Full training loop.

    Saves the best model (lowest val loss) to *checkpoint_path*.
    """
    
    num_epochs = num_epochs or cfg.NUM_EPOCHS
    checkpoint_path = checkpoint_path or cfg.CHECKPOINT_PATH
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_loss = float("inf")

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )
        val_loss, val_acc = evaluate_val(
            model, val_loader, criterion, device,
        )
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

        print(f"Epoch: [{epoch+1}/{num_epochs}]     training loss: {train_loss:.4f}     training accuracy: {train_acc:.2f}%     validation loss: {val_loss:.4f}     validation accuracy: {val_acc:.2f}%")
    