# Authors: Kenji Marshall <kenji.marshall99@gmail.com>
#          Charlotte Maschke <charlotte.maschke@mail.mcgill.ca>
#          Stefanie Blain-Moraes <stefanie.blain-moraes@mcgill.ca>
#
# License: BSD (3-clause)

import mne
import numpy as np
import matplotlib.pyplot as plt
from enum import Enum

raw_fname ="C:\\Users\\devsi\\Downloads\\sub-87957837_ses-1_task-restEC_eeg.bdf"

#####################################
### Preprocessing and psd computation
#####################################
raw= mne.io.read_raw_bdf(raw_fname, preload=True)

raw=raw.notch_filter(freqs=50)

raw_psd=raw.compute_psd()

raw_delta=raw.copy().filter(l_freq=0.5, h_freq=4)
raw_theta=raw.copy().filter(l_freq=4, h_freq=8)
raw_alpha=raw.copy().filter(l_freq=8, h_freq=13)
raw_beta=raw.copy().filter(l_freq=13, h_freq=30)
raw_gamma=raw.copy().filter(l_freq=30, h_freq=100)

raw_delta_psd=raw_delta.compute_psd(fmin=0.5, fmax=4)
raw_theta_psd=raw_theta.compute_psd(fmin=4, fmax=8)
raw_alpha_psd=raw_alpha.compute_psd(fmin=8, fmax=13)
raw_beta_psd=raw_beta.compute_psd(fmin=13, fmax=30)
raw_gamma_psd=raw_gamma.compute_psd(fmin=30, fmax=100)

###################################################
### Epochs and average across sprectral frequencies
###################################################

alpha_epochs= mne.make_fixed_length_epochs(raw_alpha, duration=2.0, preload=True,overlap=1.0)
alpha_epochs_psd= alpha_epochs.compute_psd(fmin=8, fmax=13)

delta_epochs= mne.make_fixed_length_epochs(raw_delta, duration=2.0, preload=True,overlap=1.0)
delta_epochs_psd= delta_epochs.compute_psd(fmin=0.5, fmax=4)

beta_epochs= mne.make_fixed_length_epochs(raw_beta, duration=2.0, preload=True,overlap=1.0)
beta_epochs_psd= beta_epochs.compute_psd(fmin=13, fmax=30)

theta_epochs= mne.make_fixed_length_epochs(raw_theta, duration=2.0, preload=True,overlap=1.0)
theta_epochs_psd= theta_epochs.compute_psd(fmin=4, fmax=8)

alpha_epochs_psd_avg= np.mean(alpha_epochs_psd.get_data(), axis=0)
delta_epochs_psd_avg= np.mean(delta_epochs_psd.get_data(), axis=0)
beta_epochs_psd_avg= np.mean(beta_epochs_psd.get_data(), axis=0)
theta_epochs_psd_avg= np.mean(theta_epochs_psd.get_data(), axis=0)

f3_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('F3')])

print("f3 average alpha power", f3_alpha)


###############################
### Spatial regions of channels
###############################
frontal= {}

for ch_name in raw.ch_names:
    if ch_name.startswith('F'):
        frontal[ch_name] = raw.get_data(picks=ch_name)

central= {}

for ch_name in raw.ch_names:
    if ch_name.startswith('C'):
        central[ch_name] = raw.get_data(picks=ch_name)

temporal= {}

for ch_name in raw.ch_names:
    if ch_name.startswith('T'):
        temporal[ch_name] = raw.get_data(picks=ch_name)

parietal= {}

for ch_name in raw.ch_names:
    if ch_name.startswith('P'):
        parietal[ch_name] = raw.get_data(picks=ch_name)

occipital= {}

for ch_name in raw.ch_names:
    if ch_name.startswith('O'):
        occipital[ch_name] = raw.get_data(picks=ch_name)



plt.show()