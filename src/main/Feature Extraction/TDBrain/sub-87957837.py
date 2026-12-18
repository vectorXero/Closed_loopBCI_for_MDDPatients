# Authors: Kenji Marshall <kenji.marshall99@gmail.com>
#          Charlotte Maschke <charlotte.maschke@mail.mcgill.ca>
#          Stefanie Blain-Moraes <stefanie.blain-moraes@mcgill.ca>
#
# License: BSD (3-clause)

import math

import mne
import numpy as np
import matplotlib.pyplot as plt
from enum import Enum
import pandas as pd
import networkx as nx
from mne_connectivity import spectral_connectivity_epochs


raw_fname ="C:\\Users\\devsi\\Downloads\\sub-87957837_ses-1_task-restEC_eeg.bdf"

#####################################
### Preprocessing and psd computation
#####################################
raw= mne.io.read_raw_bdf(raw_fname, preload=True)
sfreq= raw.info["sfreq"]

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

fp1_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('Fp1')])
fp2_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('Fp2')])
f7_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('F7')])
f3_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('F3')])
fz_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('Fz')])
f4_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('F4')])
f8_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('F8')])
fc3_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('FC3')])
fcz_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('FCz')])
fc4_theta= np.mean(theta_epochs_psd_avg[raw.ch_names.index('FC4')])

fp1_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('Fp1')])
fp2_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('Fp2')])
f7_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('F7')])
f3_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('F3')])
fz_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('Fz')])
f4_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('F4')])
f8_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('F8')])
fc3_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('FC3')])
fcz_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('FCz')])
fc4_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('FC4')])

t7_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('T7')])
c3_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('C3')])
cz_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('Cz')])
c4_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('C4')])
t8_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('T8')])
cp3_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('CP3')])
cpz_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('CPz')])
cp4_alpha= np.mean(alpha_epochs_psd_avg[raw.ch_names.index('CP4')])

##################################
### Activity and Regional features
##################################
fTA_assymetry= [
    math.log(fp1_theta)-math.log(fp2_theta),
    math.log(f7_theta)-math.log(f8_theta),
    math.log(f3_theta)-math.log(f4_theta),
    math.log(fc3_theta)-math.log(fc4_theta)
]

fAA_assymetry= [
    math.log(fp1_alpha)-math.log(fp2_alpha),
    math.log(f7_alpha)-math.log(f8_alpha),
    math.log(f3_alpha)-math.log(f4_alpha),
    math.log(fc3_alpha)-math.log(fc4_alpha)
]

cAA_assymetry= [
    math.log(c3_alpha)-math.log(c4_alpha),
    math.log(cp3_alpha)-math.log(cp4_alpha)
]

tAA_assymetry= [
    math.log(t7_alpha)-math.log(t8_alpha)
]

frontalAverages={
    np.mean([fp1_alpha, fp2_alpha, f7_alpha, f3_alpha, fz_alpha, f4_alpha, f8_alpha, fc3_alpha, fcz_alpha, fc4_alpha]),
    np.mean([fp1_theta, fp2_theta, f7_theta, f3_theta, fz_theta, f4_theta, f8_theta, fc3_theta, fcz_theta, fc4_theta])
}

centralAverages= {
    np.mean([c3_alpha, cz_alpha, c4_alpha, cp3_alpha, cpz_alpha, cp4_alpha]),
}

temporalAverages= {
    np.mean([t7_alpha, t8_alpha])
}

#################################
###Regional Connectivity features
#################################

frontal_chs = [ch_name for ch_name in alpha_epochs.ch_names if ch_name.startswith("F")]
frontal_alpha_epochs = alpha_epochs.copy().pick(frontal_chs)

ffamin=8
ffamax=13

conn_frontal_alpha= spectral_connectivity_epochs(
    frontal_alpha_epochs,
    method= "dpli",
    mode= "multitaper",
    sfreq= sfreq,
    fmin= ffamin,
    fmax= ffamax,
    faverage=True,
    tmin=0.0,
    mt_adaptive=False,
    n_jobs=1
)

frontal_chs = [ch_name for ch_name in theta_epochs.ch_names if ch_name.startswith("F")]
frontal_theta_epochs = theta_epochs.copy().pick(frontal_chs)

fftmin=4
fftmax=8

conn_frontal_theta= spectral_connectivity_epochs(
    frontal_theta_epochs,
    method= "dpli",
    mode= "multitaper",
    sfreq= sfreq,
    fmin= fftmin,
    fmax= fftmax,
    faverage=True,
    tmin=0.0,
    mt_adaptive=False,
    n_jobs=1
)

central_chs = [ch_name for ch_name in alpha_epochs.ch_names if ch_name.startswith("C")]
central_alpha_epochs = alpha_epochs.copy().pick(central_chs)

conn_central_alpha= spectral_connectivity_epochs(
    central_alpha_epochs,
    method= "dpli",
    mode= "multitaper",
    sfreq= sfreq,
    fmin= ffamin,
    fmax= ffamax,
    faverage=True,
    tmin=0.0,
    mt_adaptive=False,
    n_jobs=1
)

temporal_chs = [ch_name for ch_name in alpha_epochs.ch_names if ch_name.startswith("T")]
temporal_alpha_epochs = alpha_epochs.copy().pick(temporal_chs)

conn_temporal_alpha= spectral_connectivity_epochs(
    temporal_alpha_epochs,
    method= "dpli",
    mode= "multitaper",
    sfreq= sfreq,
    fmin= ffamin,
    fmax= ffamax,
    faverage=True,
    tmin=0.0,
    mt_adaptive=False,
    n_jobs=1
)



conn_overall_alpha= spectral_connectivity_epochs(
    alpha_epochs,
    method= "dpli",
    mode= "multitaper",
    sfreq= sfreq,
    fmin= ffamin,
    fmax= ffamax,
    faverage=True,
    tmin=0.0,
    mt_adaptive=False,
    n_jobs=1
)


conn_overall_theta= spectral_connectivity_epochs(
    theta_epochs,
    method= "dpli",
    mode= "multitaper",
    sfreq= sfreq,
    fmin= fftmin,
    fmax= fftmax,
    faverage=True,
    tmin=0.0,
    mt_adaptive=False,
    n_jobs=1
)
dpli_matrix_FA = conn_frontal_alpha.get_data(output="dense").squeeze()

full_matrix_FA=dpli_matrix_FA+dpli_matrix_FA.T

tril_idx_FA = np.tril_indices_from(full_matrix_FA, k=-1)

#FA Connectivity
frontal_dpli_features_FA = full_matrix_FA[tril_idx_FA]

FA_ch_names = frontal_alpha_epochs.ch_names
df_matrixFA = pd.DataFrame(full_matrix_FA, index=FA_ch_names, columns=FA_ch_names)


dpli_matrix_FT = conn_frontal_theta.get_data(output="dense").squeeze()

full_matrix_FT=dpli_matrix_FT+dpli_matrix_FT.T

tril_idx_FT = np.tril_indices_from(full_matrix_FT, k=-1)

frontal_dpli_features_FT = full_matrix_FT[tril_idx_FT]

FT_ch_names = frontal_theta_epochs.ch_names
df_matrixFT = pd.DataFrame(full_matrix_FT, index=FT_ch_names, columns=FT_ch_names)


dpli_matrix_CA = conn_central_alpha.get_data(output="dense").squeeze()

full_matrix_CA=dpli_matrix_CA+dpli_matrix_CA.T

tril_idx_CA = np.tril_indices_from(full_matrix_CA, k=-1)

frontal_dpli_features_CA = full_matrix_CA[tril_idx_CA]

CA_ch_names = central_alpha_epochs.ch_names
df_matrixCA = pd.DataFrame(full_matrix_CA, index=CA_ch_names, columns=CA_ch_names)


dpli_matrix_TA = conn_temporal_alpha.get_data(output="dense").squeeze()

full_matrix_TA=dpli_matrix_TA+dpli_matrix_TA.T

tril_idx_TA = np.tril_indices_from(full_matrix_TA, k=-1)

frontal_dpli_features_TA = full_matrix_TA[tril_idx_TA]

TA_ch_names = temporal_alpha_epochs.ch_names
df_matrixTA = pd.DataFrame(full_matrix_TA, index=TA_ch_names, columns=TA_ch_names)


dpli_matrix_OA = conn_overall_alpha.get_data(output="dense").squeeze()

dpli_matrix_OA= dpli_matrix_OA[:-7, :-7]

full_matrix_OA= dpli_matrix_OA+dpli_matrix_OA.T

tril_idx_OA = np.tril_indices_from(full_matrix_OA, k=-1)

dpli_features_OA = full_matrix_OA[tril_idx_OA]

OA_ch_names = alpha_epochs.ch_names[:-7]
df_matrixOA = pd.DataFrame(full_matrix_OA, index=OA_ch_names, columns=OA_ch_names)


dpli_matrix_OT = conn_overall_theta.get_data(output="dense").squeeze()

dpli_matrix_OT= dpli_matrix_OT[:-7, :-7]

full_matrix_OT= dpli_matrix_OT+dpli_matrix_OT.T

tril_idx_OT = np.tril_indices_from(full_matrix_OT, k=-1)

dpli_features_OT = full_matrix_OT[tril_idx_OT]

OT_ch_names = theta_epochs.ch_names[:-7]
df_matrixOT = pd.DataFrame(full_matrix_OT, index=OT_ch_names, columns=OT_ch_names)


#############################
###Network and Graph Features
#############################

G_FA= nx.Graph(df_matrixFA)

distance_matrixFA = 1 / df_matrixFA.replace(0, np.nan)

distance_matrixFA = distance_matrixFA.fillna(0)

G_distFA= nx.Graph(distance_matrixFA)

#Node strength in network
node_strengthFA= dict(G_FA.degree(weight='weight'))

#Importance of nodes part of a network
betweenness_central_FA= nx.betweenness_centrality(G_distFA, endpoints=True, weight='weight')

#Importance of nodes with electrical current
current_betweenness_central_FA= nx.current_flow_betweenness_centrality(G_distFA, weight='weight')

#Resistance of nodes in network and information flow
current_flow_closeness_central_FA= nx.current_flow_closeness_centrality(G_distFA, weight='weight')

#How close nodes are clustered together
clustering_coefficient_FA= nx.clustering(G_distFA, weight='weight')


G_FT= nx.Graph(df_matrixFT)

distance_matrixFT = 1 / df_matrixFT.replace(0, np.nan)

distance_matrixFT = distance_matrixFT.fillna(0)

G_distFT= nx.Graph(distance_matrixFT)

#Node strength in network
node_strengthFT= dict(G_FT.degree(weight='weight'))

#Importance of nodes part of a network
betweenness_central_FT= nx.betweenness_centrality(G_distFT, endpoints=True, weight='weight')

#Importance of nodes with electrical current
current_betweenness_central_FT= nx.current_flow_betweenness_centrality(G_distFT, weight='weight')

#Resistance of nodes in network and information flow
current_flow_closeness_central_FT= nx.current_flow_closeness_centrality(G_distFT, weight='weight')

#How close nodes are clustered together
clustering_coefficient_FT= nx.clustering(G_distFT, weight='weight')


G_CA= nx.Graph(df_matrixCA)

distance_matrixCA = 1 / df_matrixCA.replace(0, np.nan)

distance_matrixCA = distance_matrixCA.fillna(0)

G_distCA= nx.Graph(distance_matrixCA)

#Node strength in network
node_strengthCA= dict(G_CA.degree(weight='weight'))

#Importance of nodes part of a network
betweenness_central_CA= nx.betweenness_centrality(G_distCA, endpoints=True, weight='weight')

#Importance of nodes with electrical current
current_betweenness_central_CA= nx.current_flow_betweenness_centrality(G_distCA, weight='weight')

#Resistance of nodes in network and information flow
current_flow_closeness_central_CA= nx.current_flow_closeness_centrality(G_distCA, weight='weight')

#How close nodes are clustered together
clustering_coefficient_CA= nx.clustering(G_distCA, weight='weight')


print("nodestrenghFT", node_strengthFA)
print("betweennesscentralFT", betweenness_central_FA)
print("current_betweenness_centralFT", current_betweenness_central_FA)
print("current_flow_closeness_centralFT", current_flow_closeness_central_FA)
print("clustering_coefficientFT", clustering_coefficient_FA)


plt.show()