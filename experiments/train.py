import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import mlflow
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Import your actual code
from ml_core.models.mlp import LateFusionMLP
from ml_core.data.dataset import TCGAMultimodalDataset

def train(config_path):
    # 1. Load Config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 2. Setup Device & Seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.get("seed", 42))

    # 3. Prepare Data
    print("Loading Dataset...")
    train_ds = TCGAMultimodalDataset(split="train", cfg=config)
    val_ds = TCGAMultimodalDataset(split="val", cfg=config)

    train_loader = DataLoader(train_ds, batch_size=config["training"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["training"]["batch_size"], shuffle=False)

    # 4. Initialize Model
    model = LateFusionMLP(config["model"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    
    # SCHEDULER: Reduce LR if validation loss stops improving
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True)

    # 5. MLflow Tracking
    mlflow.set_experiment(config.get("run_name", "default_run"))
    
    with mlflow.start_run():
        mlflow.log_params(config["model"])
        mlflow.log_params(config["training"])

        epochs = config["training"]["epochs"]
        print(f"Starting training for {epochs} epochs...")
        
        best_val_loss = float('inf')

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            
            # --- Training Loop ---
            for x_vis, x_txt, y, _ in train_loader:
                x_vis, x_txt, y = x_vis.to(device), x_txt.to(device), y.to(device)

                optimizer.zero_grad()
                logits = model(x_vis, x_txt)
                loss = criterion(logits, y)
                loss.backward()

                # REAL GRADIENT NORM CALCULATION
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                
                optimizer.step()
                total_loss += loss.item()

            avg_train_loss = total_loss / len(train_loader)

            # --- Validation Loop ---
            model.eval()
            val_loss = 0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for x_vis, x_txt, y, _ in val_loader:
                    x_vis, x_txt, y = x_vis.to(device), x_txt.to(device), y.to(device)
                    logits = model(x_vis, x_txt)
                    loss = criterion(logits, y)
                    val_loss += loss.item()
                    
                    preds = torch.argmax(logits, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(y.cpu().numpy())

            avg_val_loss = val_loss / len(val_loader)
            val_acc = accuracy_score(all_labels, all_preds)
            
            # Update Scheduler
            scheduler.step(avg_val_loss)
            current_lr = optimizer.param_groups[0]['lr']

            # Log Metrics
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
            mlflow.log_metric("val_loss", avg_val_loss, step=epoch)
            mlflow.log_metric("val_accuracy", val_acc, step=epoch)
            mlflow.log_metric("gradient_norm", total_norm, step=epoch)
            mlflow.log_metric("learning_rate", current_lr, step=epoch)

            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} | Val Acc={val_acc:.4f} | GradNorm={total_norm:.4f}")

            # Save best model
            if epoch == 0 or avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), "model.pt")
                print("  -> Saved new best model.")
                
                # Log Confusion Matrix (Every time we save a best model)
                cm = confusion_matrix(all_labels, all_preds)
                fig, ax = plt.subplots(figsize=(10,10))
                sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', ax=ax)
                plt.ylabel('Actual')
                plt.xlabel('Predicted')
                plt.title(f'Confusion Matrix (Epoch {epoch+1})')
                mlflow.log_figure(fig, f"confusion_matrix_epoch_{epoch+1}.png")
                plt.close(fig)

    print("Training Finished!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config yaml")
    args = parser.parse_args()
    
    train(args.config)