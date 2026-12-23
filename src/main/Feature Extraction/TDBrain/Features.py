# Authors: Kenji Marshall <kenji.marshall99@gmail.com>
#          Charlotte Maschke <charlotte.maschke@mail.mcgill.ca>
#          Stefanie Blain-Moraes <stefanie.blain-moraes@mcgill.ca>
#
# License: BSD (3-clause)

import math
import sklearn

import mne
import numpy as np
import matplotlib.pyplot as plt
from enum import Enum
import pandas as pd
import networkx as nx
from mne_connectivity import spectral_connectivity_epochs

#####################################
### Preprocessing and psd computation
#####################################


class FeatureExtraction:
    @staticmethod
    def getFeatures (fileName):
        raw = mne.io.read_raw_bdf(fileName, preload=True)

        print("Fp1 first 10 samples:",
            raw.get_data(picks=["Fp1"])[0, :10])        
        sfreq= raw.info["sfreq"]

        raw=raw.notch_filter(freqs=50)

        raw= raw.filter(l_freq= 1.0, h_freq= 45.0)

        raw_theta=raw.copy().filter(l_freq=4, h_freq=8)
        raw_alpha=raw.copy().filter(l_freq=8, h_freq=13)
        raw_beta= raw.copy().filter(l_freq= 13, h_freq= 30)

        ###################################################
        ### Epochs and average across sprectral frequencies
        ###################################################

        broadband_epochs= mne.make_fixed_length_epochs(raw, duration=2.0, preload= True, overlap=1.0)
        broadband_epochs_psd= broadband_epochs= broadband_epochs.compute_psd(fmin= 1, fmax=45)

        alpha_epochs= mne.make_fixed_length_epochs(raw_alpha, duration=2.0, preload=True,overlap=1.0)
        alpha_epochs_psd= alpha_epochs.compute_psd(fmin=8, fmax=13)

        theta_epochs= mne.make_fixed_length_epochs(raw_theta, duration=2.0, preload=True,overlap=1.0)
        theta_epochs_psd= theta_epochs.compute_psd(fmin=4, fmax=8)

        beta_epochs= mne.make_fixed_length_epochs(raw_beta,duration= 2.0, preload=True, overlap= 1.0)
        beta_epochs_psd= beta_epochs.compute_psd(fmin= 13, fmax= 30)

        broadband_epochs_psd_avg= np.mean(broadband_epochs_psd.get_data(), axis=0)
        alpha_epochs_psd_avg= np.mean(alpha_epochs_psd.get_data(), axis=0)
        theta_epochs_psd_avg= np.mean(theta_epochs_psd.get_data(), axis=0)
        beta_epochs_psd_avg= np.mean(beta_epochs_psd.get_data(), axis=0)

        total_node_avg= np.mean(broadband_epochs_psd_avg[:26], axis=1)
        alpha_node_avg= np.mean(alpha_epochs_psd_avg[:26], axis=1)
        theta_node_avg= np.mean(theta_epochs_psd_avg[:26], axis=1)
        beta_node_avg= np.mean(beta_epochs_psd_avg[:26], axis=1)
        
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

        fp1_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('Fp1')])
        fp2_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('Fp2')])
        f7_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('F7')])
        f3_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('F3')])
        fz_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('Fz')])
        f4_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('F4')])
        f8_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('F8')])
        fc3_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('FC3')])
        fcz_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('FCz')])
        fc4_beta= np.mean(beta_epochs_psd_avg[raw.ch_names.index('FC4')])

        ##################################
        ### Activity and Regional features
        ##################################

        rel_theta= theta_node_avg/total_node_avg
        rel_alpha= alpha_node_avg/total_node_avg
        rel_beta= beta_node_avg/total_node_avg

        theta_alpha_rat= theta_node_avg/alpha_node_avg
        theta_beta_rat= theta_node_avg/beta_node_avg
        alpha_beta_rat= alpha_node_avg/beta_node_avg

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

        fBA_assymetry= [
            math.log(fp1_beta)-math.log(fp2_beta),
            math.log(f7_beta)-math.log(f8_beta),
            math.log(f3_beta)-math.log(f4_beta),
            math.log(fc3_beta)-math.log(fc4_beta)
        ]

        cAA_assymetry= [
        math.log(c3_alpha)-math.log(c4_alpha),
        math.log(cp3_alpha)-math.log(cp4_alpha)
        ]

        tAA_assymetry= [
        math.log(t7_alpha)-math.log(t8_alpha)
        ]

        frontalAverages=[
        np.mean([fp1_alpha, fp2_alpha, f7_alpha, f3_alpha, fz_alpha, f4_alpha, f8_alpha, fc3_alpha, fcz_alpha, fc4_alpha]),
        np.mean([fp1_theta, fp2_theta, f7_theta, f3_theta, fz_theta, f4_theta, f8_theta, fc3_theta, fcz_theta, fc4_theta])
        ]

        centralAverages= [
        np.mean([c3_alpha, cz_alpha, c4_alpha, cp3_alpha, cpz_alpha, cp4_alpha]),
        ]

        temporalAverages= [
        np.mean([t7_alpha, t8_alpha])
        ]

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
        frontal_chs = [ch_name for ch_name in alpha_epochs.ch_names if ch_name.startswith("F")]
        frontal_beta_epochs = beta_epochs.copy().pick(frontal_chs)

        ffbmin=13
        ffbmax=30

        conn_frontal_beta= spectral_connectivity_epochs(
        frontal_beta_epochs,
        method= "dpli",
        mode= "multitaper",
        sfreq= sfreq,
        fmin= ffbmin,
        fmax= ffbmax,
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

        conn_overall_beta= spectral_connectivity_epochs(
        beta_epochs,
        method= "dpli",
        mode= "multitaper",
        sfreq= sfreq,
        fmin= ffbmin,
        fmax= ffbmax,
        faverage=True,
        tmin=0.0,
        mt_adaptive=False,
        n_jobs=1
        )

        dpli_matrix_OB = conn_overall_beta.get_data(output="dense").squeeze()

        dpli_matrix_OA= dpli_matrix_OB[:-7, :-7]
        
        full_matrix_OB=dpli_matrix_OB+dpli_matrix_OB.T

        tril_idx_OB = np.tril_indices_from(full_matrix_OB, k=-1)

        dpli_features_OB = full_matrix_OB[tril_idx_OB]
        #
        #
        dpli_matrix_FB = conn_frontal_beta.get_data(output="dense").squeeze()

        full_matrix_FB=dpli_matrix_FB+dpli_matrix_FB.T

        tril_idx_FB = np.tril_indices_from(full_matrix_FB, k=-1)

        frontal_dpli_features_FB = full_matrix_FB[tril_idx_FB]
        #
        #
        dpli_matrix_FA = conn_frontal_alpha.get_data(output="dense").squeeze()

        full_matrix_FA=dpli_matrix_FA+dpli_matrix_FA.T

        tril_idx_FA = np.tril_indices_from(full_matrix_FA, k=-1)

        pli_matrix_FA = np.zeros_like(dpli_matrix_FA)

        pli_matrix_FA[tril_idx_FA] = (
        2 * np.abs(dpli_matrix_FA[tril_idx_FA] - 0.5)
        )

        pli_matrix_FA = pli_matrix_FA + pli_matrix_FA.T

        np.fill_diagonal(pli_matrix_FA, 0)

        frontal_dpli_features_FA = full_matrix_FA[tril_idx_FA]

        FA_ch_names = frontal_alpha_epochs.ch_names
        df_matrixFA = pd.DataFrame(full_matrix_FA, index=FA_ch_names, columns=FA_ch_names)
        #
        #
        dpli_matrix_FT = conn_frontal_theta.get_data(output="dense").squeeze()

        full_matrix_FT=dpli_matrix_FT+dpli_matrix_FT.T

        tril_idx_FT = np.tril_indices_from(full_matrix_FT, k=-1)

        pli_matrix_FT = np.zeros_like(dpli_matrix_FT)

        pli_matrix_FT[tril_idx_FT] = (
        2 * np.abs(dpli_matrix_FT[tril_idx_FT] - 0.5)
        )

        pli_matrix_FT = pli_matrix_FT + pli_matrix_FT.T

        np.fill_diagonal(pli_matrix_FT, 0)

        frontal_dpli_features_FT = full_matrix_FT[tril_idx_FT]

        FT_ch_names = frontal_theta_epochs.ch_names
        df_matrixFT = pd.DataFrame(full_matrix_FT, index=FT_ch_names, columns=FT_ch_names)
        #
        #
        dpli_matrix_CA = conn_central_alpha.get_data(output="dense").squeeze()

        full_matrix_CA=dpli_matrix_CA+dpli_matrix_CA.T

        tril_idx_CA = np.tril_indices_from(full_matrix_CA, k=-1)

        pli_matrix_CA = np.zeros_like(dpli_matrix_CA)

        pli_matrix_CA[tril_idx_CA] = (
        2 * np.abs(dpli_matrix_CA[tril_idx_CA] - 0.5)
        )

        pli_matrix_CA = pli_matrix_CA + pli_matrix_CA.T

        np.fill_diagonal(pli_matrix_CA, 0)

        frontal_dpli_features_CA = full_matrix_CA[tril_idx_CA]

        CA_ch_names = central_alpha_epochs.ch_names
        df_matrixCA = pd.DataFrame(full_matrix_CA, index=CA_ch_names, columns=CA_ch_names)
        #
        #
        dpli_matrix_TA = conn_temporal_alpha.get_data(output="dense").squeeze()

        full_matrix_TA=dpli_matrix_TA+dpli_matrix_TA.T

        tril_idx_TA = np.tril_indices_from(full_matrix_TA, k=-1)

        pli_matrix_TA = np.zeros_like(dpli_matrix_TA)

        pli_matrix_TA[tril_idx_TA] = (
        2 * np.abs(dpli_matrix_TA[tril_idx_TA] - 0.5)
        )

        pli_matrix_TA = pli_matrix_TA + pli_matrix_TA.T

        np.fill_diagonal(pli_matrix_TA, 0)

        frontal_dpli_features_TA = full_matrix_TA[tril_idx_TA]

        TA_ch_names = temporal_alpha_epochs.ch_names
        df_matrixTA = pd.DataFrame(full_matrix_TA, index=TA_ch_names, columns=TA_ch_names)
        #
        #
        dpli_matrix_OA = conn_overall_alpha.get_data(output="dense").squeeze()

        dpli_matrix_OA= dpli_matrix_OA[:-7, :-7]

        full_matrix_OA= dpli_matrix_OA+dpli_matrix_OA.T

        tril_idx_OA = np.tril_indices_from(full_matrix_OA, k=-1)

        pli_matrix_OA = np.zeros_like(dpli_matrix_OA)

        pli_matrix_OA[tril_idx_OA] = (
        2 * np.abs(dpli_matrix_OA[tril_idx_OA] - 0.5)
        )

        pli_matrix_OA = pli_matrix_OA + pli_matrix_OA.T

        np.fill_diagonal(pli_matrix_OA, 0)

        dpli_features_OA = full_matrix_OA[tril_idx_OA]

        OA_ch_names = alpha_epochs.ch_names[:-7]

        df_matrixOA = pd.DataFrame(full_matrix_OA, index=OA_ch_names, columns=OA_ch_names)
        #
        #
        dpli_matrix_OT = conn_overall_theta.get_data(output="dense").squeeze()

        dpli_matrix_OT= dpli_matrix_OT[:-7, :-7]

        full_matrix_OT= dpli_matrix_OT+dpli_matrix_OT.T

        tril_idx_OT = np.tril_indices_from(full_matrix_OT, k=-1)

        pli_matrix_OT = np.zeros_like(dpli_matrix_OT)

        pli_matrix_OT[tril_idx_OT] = (
        2 * np.abs(dpli_matrix_OT[tril_idx_OT] - 0.5)
        )

        pli_matrix_OT = pli_matrix_OT + pli_matrix_OT.T

        np.fill_diagonal(pli_matrix_OT, 0)

        dpli_features_OT = full_matrix_OT[tril_idx_OT]
        OT_ch_names = theta_epochs.ch_names[:-7]
        df_matrixOT = pd.DataFrame(full_matrix_OT, index=OT_ch_names, columns=OT_ch_names)

        #############################
        ###Network and Graph Features
        #############################

        G_FA= nx.Graph(pli_matrix_FA)

        distance_matrixFA = np.divide(
        1,
        pli_matrix_FA,
        out=np.zeros_like(pli_matrix_FA),
        where=pli_matrix_FA != 0
        )


        G_distFA= nx.Graph(distance_matrixFA)

        #Node strength in network
        node_strengthFA= dict(G_FA.degree(weight='weight'))

        #Importance of nodes part of a network
        betweenness_central_FA= nx.betweenness_centrality(G_distFA, endpoints=True, weight='weight')

        #Importance of nodes with electrical current
        current_betweenness_central_FA= nx.current_flow_betweenness_centrality(G_FA, weight='weight')

        #Resistance of nodes in network and information flow
        current_flow_closeness_central_FA= nx.current_flow_closeness_centrality(G_FA, weight='weight')

        #How close nodes are clustered together
        clustering_coefficient_FA= nx.clustering(G_FA, weight='weight')


        G_FT= nx.Graph(pli_matrix_FT)

        distance_matrixFT = np.divide(
        1,
        pli_matrix_FT,
        out=np.zeros_like(pli_matrix_FT),
        where=pli_matrix_FT != 0
        )


        G_distFT= nx.Graph(distance_matrixFT)

        #Node strength in network
        node_strengthFT= dict(G_FT.degree(weight='weight'))

        #Importance of nodes part of a network
        betweenness_central_FT= nx.betweenness_centrality(G_distFT, endpoints=True, weight='weight')

        #Importance of nodes with electrical current
        current_betweenness_central_FT= nx.current_flow_betweenness_centrality(G_FT, weight='weight')

        #Resistance of nodes in network and information flow
        current_flow_closeness_central_FT= nx.current_flow_closeness_centrality(G_FT, weight='weight')

        #How close nodes are clustered together
        clustering_coefficient_FT= nx.clustering(G_FT, weight='weight')


        G_CA= nx.Graph(pli_matrix_CA)

        distance_matrixCA = np.divide(
        1,
        pli_matrix_CA,
        out=np.zeros_like(pli_matrix_CA),
        where=pli_matrix_CA != 0
        )


        G_distCA= nx.Graph(distance_matrixCA)

        #Node strength in network
        node_strengthCA= dict(G_CA.degree(weight='weight'))

        #Importance of nodes part of a network
        betweenness_central_CA= nx.betweenness_centrality(G_distCA, endpoints=True, weight='weight')

        #Importance of nodes with electrical current
        current_betweenness_central_CA= nx.current_flow_betweenness_centrality(G_CA, weight='weight')

        #Resistance of nodes in network and information flow
        current_flow_closeness_central_CA= nx.current_flow_closeness_centrality(G_CA, weight='weight')

        #How close nodes are clustered together
        clustering_coefficient_CA= nx.clustering(G_CA, weight='weight')


        G_OA= nx.Graph(pli_matrix_OA)

        distance_matrixOA = np.divide(
        1,
        pli_matrix_OA,
        out=np.zeros_like(pli_matrix_OA),
        where=pli_matrix_OA != 0
        )


        G_distOA= nx.Graph(distance_matrixOA)

        #Node strength in network
        node_strengthOA= dict(G_OA.degree(weight='weight'))

        #Importance of nodes part of a network
        betweenness_central_OA= nx.betweenness_centrality(G_distOA, endpoints=True, weight='weight')

        #Importance of nodes with electrical current
        current_betweenness_central_OA= nx.current_flow_betweenness_centrality(G_OA, weight='weight')

        #Resistance of nodes in network and information flow
        current_flow_closeness_central_OA= nx.current_flow_closeness_centrality(G_OA, weight='weight')

        #How close nodes are clustered together
        clustering_coefficient_OA= nx.clustering(G_OA, weight='weight')


        G_OT= nx.Graph(pli_matrix_OT)

        distance_matrixOT = np.divide(
        1,
        pli_matrix_OT,
        out=np.zeros_like(pli_matrix_OT),
        where=pli_matrix_OT != 0
        )


        G_distOT= nx.Graph(distance_matrixOT)

        #Node strength in network
        node_strengthOT= dict(G_OT.degree(weight='weight'))

        #Importance of nodes part of a network
        betweenness_central_OT= nx.betweenness_centrality(G_distOT, endpoints=True, weight='weight')

        #Importance of nodes with electrical current
        current_betweenness_central_OT= nx.current_flow_betweenness_centrality(G_OT, weight='weight')

        #Resistance of nodes in network and information flow
        current_flow_closeness_central_OT= nx.current_flow_closeness_centrality(G_OT, weight='weight')

        #How close nodes are clustered together
        clustering_coefficient_OT= nx.clustering(G_OT, weight='weight')

        raw_features= [rel_theta, rel_alpha, rel_beta, theta_alpha_rat, theta_beta_rat, alpha_beta_rat, fTA_assymetry, fAA_assymetry, fBA_assymetry, cAA_assymetry, tAA_assymetry, 
        frontalAverages, centralAverages, temporalAverages, 
        frontal_dpli_features_FA, frontal_dpli_features_FT, frontal_dpli_features_FB, frontal_dpli_features_CA, 
        frontal_dpli_features_TA, dpli_features_OA,  
        dpli_features_OT, dpli_features_OB, node_strengthFA, betweenness_central_FA,current_betweenness_central_FA, 
        current_flow_closeness_central_FA, clustering_coefficient_FA, node_strengthFT, 
        betweenness_central_FT, current_betweenness_central_FT, current_flow_closeness_central_FT,
        clustering_coefficient_FT, node_strengthCA, betweenness_central_CA, current_betweenness_central_CA,
        current_flow_closeness_central_CA, clustering_coefficient_CA, node_strengthOA, betweenness_central_OA,
        current_betweenness_central_OA, current_flow_closeness_central_OA, clustering_coefficient_OA, node_strengthOT,
        betweenness_central_OT, current_betweenness_central_OT, current_flow_closeness_central_OT, clustering_coefficient_OT]
        start = 1

        for i, group in enumerate(raw_features):

            if isinstance(group, dict):
                length = len(group)
            else:
                length = np.asarray(group).size

            end = start + length - 1

            print(f"Group {i+1}: Features {start}–{end}")

            start = end + 1
        
        featuresArray = np.concatenate([
            np.asarray(
                [x[k] for k in sorted(x)] if isinstance(x, dict) else x,
                dtype=float
            ).ravel()
            for x in raw_features
        ])


        return featuresArray