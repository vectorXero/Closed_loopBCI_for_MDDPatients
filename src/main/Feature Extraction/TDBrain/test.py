import mne
import numpy as np

path = r"C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87957837\ses-1\eeg\sub-87957837_ses-1_task-restEC_eeg.bdf"

# Load channel information without loading all EEG samples
raw = mne.io.read_raw_bdf(path, preload=False, verbose=False)

# Match the original Features.py ordering
channel_names = raw.ch_names[:-7]

n_channels = len(channel_names)

# Same lower-triangle ordering as Features.py
rows, cols = np.tril_indices(n_channels, k=-1)

# Feature numbers from your ReliefF results
top_alpha = [377, 382, 386, 378, 375, 376, 390, 379]
top_theta = [715, 719]

print("\nTOP OVERALL ALPHA CONNECTIONS")

for feature in top_alpha:
    index = feature - 122

    i = rows[index]
    j = cols[index]

    print(f"Feature_{feature}: {channel_names[i]} - {channel_names[j]}")

print("\nTOP OVERALL THETA CONNECTIONS")

for feature in top_theta:
    index = feature - 447

    i = rows[index]
    j = cols[index]

    print(f"Feature_{feature}: {channel_names[i]} - {channel_names[j]}")