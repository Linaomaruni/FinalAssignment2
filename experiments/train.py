import argparse

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from ml_core.data.dataset import TCGAMultimodalDataset
from ml_core.models.mlp import LateFusionMLP


def train(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("mlops-tcga-fusion")

    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    with mlflow.start_run(run_name=config.get("run_name", "experiment")):
        print(f"Starting run with seed: {seed}")
        
        mlflow.log_params(config["model"])
        mlflow.log_params(config["training"])
        
        print("Loading Dataset...")
        train_dataset = TCGAMultimodalDataset("train", config)
        train_loader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"], shuffle=True)
        
        model = LateFusionMLP(config["model"])
        
        lr = float(config["training"].get("learning_rate", 1e-3))
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
        criterion = nn.CrossEntropyLoss()

        epochs = config["training"].get("epochs", 5)
        print(f"Starting training for {epochs} epochs...")

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()
            
            epoch_loss = 0.0
            total_norm = 0.0
            
            for batch in train_loader:
                x_vis, x_txt, y, pid = batch
                
                outputs = model(x_vis=x_vis, x_txt=x_txt)
                loss = criterion(outputs, y)

                loss.backward()

                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                
                optimizer.step()
                epoch_loss += loss.item()
            
            total_norm = total_norm ** 0.5
            avg_loss = epoch_loss / len(train_loader)
            
            scheduler.step(avg_loss)
            current_lr = optimizer.param_groups[0]['lr']

            mlflow.log_metrics({
                "train_loss": avg_loss,
                "gradient_norm": total_norm,
                "learning_rate": current_lr
            }, step=epoch)
            
            print(f"Epoch {epoch}: Loss={avg_loss:.4f} | GradNorm={total_norm:.4f}")

        print("Generating Confusion Matrix...")
        model.eval()
        all_preds = []
        all_true = []
        
        with torch.no_grad():
            for batch in train_loader:
                x_vis, x_txt, y, _ = batch
                logits = model(x_vis, x_txt)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.numpy())
                all_true.extend(y.numpy())

        cm = confusion_matrix(all_true, all_preds, labels=np.arange(32))
        fig, ax = plt.subplots(figsize=(10, 10))
        sns.heatmap(cm, annot=False, cmap='Blues', ax=ax)
        ax.set_title("Confusion Matrix (Mock Data)")
        
        mlflow.log_figure(fig, "confusion_matrix.png")
        
        print("Saving model to model.pt...")
        torch.save(model.state_dict(), "model.pt")
        mlflow.log_artifact("model.pt")

        print("Training Finished! Model saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    train(args.config)
