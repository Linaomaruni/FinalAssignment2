import json
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd

class TCGAMultimodalDataset(Dataset):
    def __init__(self, split: str, cfg: dict):
        self.split = split
        data_cfg = cfg["data"]
        
        # Paths
        self.visual_path = data_cfg["visual_embeddings_path"]
        self.text_path = data_cfg["text_embeddings_path"]
        self.splits_dir = Path(data_cfg["splits_dir"])
        
        # 1. Load PIDs
        with open(self.splits_dir / f"{split}.json", "r") as f:
            self.patient_ids = json.load(f)

        # 2. Load Visual Data (Pickle)
        with open(self.visual_path, "rb") as f:
            self.visual_data = pickle.load(f)

        # 3. Load Text Data (Pickle)
        # Checks if file exists (since text job might still be running on Snellius)
        if Path(self.text_path).exists():
            with open(self.text_path, "rb") as f:
                self.text_data = pickle.load(f)
        else:
            self.text_data = {}

        # 4. Load Labels
        with open(data_cfg.get("label_mapping", "data/label_mapping.json"), "r") as f:
            self.class_to_idx = json.load(f)
            
        df = pd.read_csv(data_cfg["labels_path"])
        self.pid_to_label = dict(zip(df["patient_id"], df["cancer_type"]))

    def _extract_embeddings(self, value):
        """Robustly extracts embeddings from Dict, List, or Array."""
        embeddings = []
        if isinstance(value, dict):
            for v in value.values():
                embeddings.append(np.asarray(v))
        elif isinstance(value, list):
            for v in value:
                embeddings.append(np.asarray(v))
        elif isinstance(value, np.ndarray):
            if value.ndim == 1:
                embeddings.append(value)
            else:
                for i in range(value.shape[0]):
                    embeddings.append(value[i])
        return embeddings

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]

        # A. Visual (Robust Extraction + Mean Pooling)
        raw_vis = self.visual_data.get(pid, None)
        if raw_vis is None:
            vis_emb = np.zeros(768)
        else:
            emb_list = self._extract_embeddings(raw_vis)
            if len(emb_list) == 0:
                vis_emb = np.zeros(768)
            else:
                vis_stack = np.stack(emb_list)
                vis_emb = np.mean(vis_stack, axis=0)
        
        x_vis = torch.tensor(vis_emb, dtype=torch.float32)

        # B. Text
        txt_emb = self.text_data.get(pid, np.zeros(768))
        x_txt = torch.tensor(txt_emb, dtype=torch.float32)

        # C. Label
        label_str = self.pid_to_label.get(pid)
        y = torch.tensor(self.class_to_idx.get(label_str, 0), dtype=torch.long)

        return x_vis, x_txt, y, pid
