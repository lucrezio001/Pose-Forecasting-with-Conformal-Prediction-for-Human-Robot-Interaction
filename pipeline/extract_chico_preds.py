"""extract_chico_preds. Preprocessing script. Runs the SeS-GCN teacher model to extract pose predictions.

Usage (from the repository root):
    python pipeline/extract_chico_preds.py --split calib   # -> chico_calib_extraction.pkl
    python pipeline/extract_chico_preds.py --split test    # -> chico_extraction.pkl
"""
import argparse
import os
import sys

# Add repo root to sys.path so models/ and utils_chico/ are resolvable when
# this script is run as `python pipeline/extract_chico_preds.py` from the repo root.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import numpy as np
import pickle as pk
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models.SeSGCN_teacher import Model
from utils_chico.data_utils import normal_actions, abnorm_actions

# --- CONFIGURATION ---
DATA_PATH = r'data/CHICO/dataset'
CKPT_PATH = r'checkpoints/chico/chico_3d_25frames_Teacher'
# split -> (subjects, output file); file names match config.yaml (val_data / test_data)
SPLITS = {
    'calib': (['S00', 'S04'], 'chico_calib_extraction.pkl'),
    'test':  (['S02', 'S03', 'S18', 'S19'], 'chico_extraction.pkl'),
}

IN_FRAMES = 10
OUT_FRAMES = 25
JOINTS = 15

# 1. CUSTOM DATASET (extracts Human + Robot sliding windows)
class ChicoExtractionDataset(Dataset):
    def __init__(self, data_path, subjects, input_tf=10, output_tf=25, win_stride=1):
        self.data_path = data_path
        self.in_tf = input_tf
        self.out_tf = output_tf
        self.win_size = input_tf + output_tf
        self.win_stride = win_stride

        self.subjects = subjects
        self.actions = normal_actions + abnorm_actions

        print("Building extraction dataset...")
        self.windows_human, self.windows_robot = self.build_dataset()
        print(f"Dataset ready. Total clips: {self.windows_human.shape[0]}")

    def build_dataset(self):
        all_human, all_robot = [], []
        for subject in self.subjects:
            sub_path = os.path.join(self.data_path, subject)
            if not os.path.exists(sub_path):
                raise FileNotFoundError(f"CHICO subject folder not found: {sub_path}")

            # sorted: os.listdir order depends on the filesystem, and the clip order
            # determines the seeded train/val split of the calibration set
            sub_actions_paths = [os.path.join(sub_path, act) for act in sorted(os.listdir(sub_path)) if act in self.actions]
            for act_path in sub_actions_paths:
                with open(act_path, 'rb') as f:
                    all_data = pk.load(f)

                h_data = np.stack([x[0] for x in all_data], axis=0)  # Human
                r_data = np.stack([x[1] for x in all_data], axis=0)  # Robot

                # Sliding window extraction
                T = h_data.shape[0]
                iterations = np.ceil((T - self.win_size) / self.win_stride).astype(int) + 1
                for segment in range(iterations):
                    start = self.win_stride * segment
                    end = start + self.win_size
                    curr_h = h_data[start:end]
                    curr_r = r_data[start:end]
                    if curr_h.shape[0] == self.win_size:
                        all_human.append(curr_h)
                        all_robot.append(curr_r)

        return np.stack(all_human, axis=0), np.stack(all_robot, axis=0)

    def __len__(self):
        return self.windows_human.shape[0]

    def __getitem__(self, index):
        return self.windows_human[index], self.windows_robot[index]


# 2. MAIN EXTRACTION FUNCTION
def main(split):
    subjects, output_file = SPLITS[split]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load SeS-GCN model
    print("Initialising SeS-GCN model...")
    model = Model(input_channels=3, input_time_frame=IN_FRAMES,
                  output_time_frame=OUT_FRAMES, st_gcnn_dropout=0.1,
                  joints_to_consider=JOINTS, n_txcnn_layers=4,
                  txc_kernel_size=[3,3], txc_dropout=0.0).to(device)

    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    dataset = ChicoExtractionDataset(DATA_PATH, subjects)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

    all_preds = []
    all_targets_h = []
    all_targets_r = []

    print("Extracting predictions...")
    with torch.no_grad():
        for batch_h, batch_r in tqdm(loader):
            batch_h = batch_h.float().to(device)

            # Network input: first 10 frames, reshaped to (B, C, T, V)
            seq_in = batch_h[:, :IN_FRAMES].view(-1, IN_FRAMES, JOINTS, 3).permute(0, 3, 1, 2)

            # Network prediction
            preds = model(seq_in)

            # Reshape to (B, T, V, C) = (Batch, 25, 15, 3)
            preds = preds.permute(0, 1, 3, 2).contiguous()

            # Targets: the 25 future ground-truth frames
            target_h = batch_h[:, IN_FRAMES:].cpu().numpy()
            target_r = batch_r[:, IN_FRAMES:].numpy()

            all_preds.append(preds.cpu().numpy())
            all_targets_h.append(target_h)
            all_targets_r.append(target_r)

    # Assemble and save
    final_dict = {
        'preds': np.concatenate(all_preds, axis=0),              # (N_clips, 25, 15, 3)
        'targets_human': np.concatenate(all_targets_h, axis=0),  # (N_clips, 25, 15, 3)
        'targets_robot': np.concatenate(all_targets_r, axis=0)   # (N_clips, 25, 9, 3)
    }

    print(f"Saving to {output_file}...")
    with open(output_file, 'wb') as f:
        pk.dump(final_dict, f)

    print(f"Done. Saved {final_dict['preds'].shape[0]} clips.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=sorted(SPLITS), required=True,
                    help="calib: subjects S00, S04; test: S02, S03, S18, S19")
    main(ap.parse_args().split)