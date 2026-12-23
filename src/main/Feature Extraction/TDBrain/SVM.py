import sklearn
from sklearn import svm
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import Features
import demographics
import pandas as pd
from skrebate import ReliefF
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, auc, accuracy_score
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.base import clone
from pathlib import Path
from sklearn.decomposition import PCA

hsub_87957837 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87957837\ses-1\eeg\sub-87957837_ses-1_task-restEC_eeg.bdf'
hsub_87957881 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87957881\ses-1\eeg\sub-87957881_ses-1_task-restEC_eeg.bdf'
hsub_87957969 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87957969\ses-1\eeg\sub-87957969_ses-1_task-restEC_eeg.bdf'
hsub_87958013 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958013\ses-1\eeg\sub-87958013_ses-1_task-restEC_eeg.bdf'
hsub_87958057 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958057\ses-1\eeg\sub-87958057_ses-1_task-restEC_eeg.bdf'
hsub_87958061 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958061\ses-1\eeg\sub-87958061_ses-1_task-restEC_eeg.bdf'
hsub_87958105 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958105\ses-1\eeg\sub-87958105_ses-1_task-restEC_eeg.bdf'
hsub_87958149 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958149\ses-1\eeg\sub-87958149_ses-1_task-restEC_eeg.bdf'
hsub_87958197 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958197\ses-1\eeg\sub-87958197_ses-1_task-restEC_eeg.bdf'
hsub_87958285 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958285\ses-1\eeg\sub-87958285_ses-1_task-restEC_eeg.bdf'
hsub_87958417 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958417\ses-1\eeg\sub-87958417_ses-1_task-restEC_eeg.bdf'
hsub_87958509 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958509\ses-1\eeg\sub-87958509_ses-1_task-restEC_eeg.bdf'
hsub_87958601 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958601\ses-1\eeg\sub-87958601_ses-1_task-restEC_eeg.bdf'
hsub_87958645 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958645\ses-1\eeg\sub-87958645_ses-1_task-restEC_eeg.bdf'
hsub_87958733 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958733\ses-1\eeg\sub-87958733_ses-1_task-restEC_eeg.bdf'
hsub_87958957 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87958957\ses-1\eeg\sub-87958957_ses-1_task-restEC_eeg.bdf'
hsub_87959005 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959005\ses-1\eeg\sub-87959005_ses-1_task-restEC_eeg.bdf'
hsub_87959049 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959049\ses-1\eeg\sub-87959049_ses-1_task-restEC_eeg.bdf'
hsub_87959093 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959093\ses-1\eeg\sub-87959093_ses-1_task-restEC_eeg.bdf'
hsub_87959137 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959137\ses-1\eeg\sub-87959137_ses-1_task-restEC_eeg.bdf'
hsub_87959141 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959141\ses-1\eeg\sub-87959141_ses-1_task-restEC_eeg.bdf'
hsub_87959185 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959185\ses-1\eeg\sub-87959185_ses-1_task-restEC_eeg.bdf'
hsub_87959229 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959229\ses-1\eeg\sub-87959229_ses-1_task-restEC_eeg.bdf'
hsub_87959273 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959273\ses-1\eeg\sub-87959273_ses-1_task-restEC_eeg.bdf'
hsub_87959317 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959317\ses-1\eeg\sub-87959317_ses-1_task-restEC_eeg.bdf'
hsub_87959361 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959361\ses-1\eeg\sub-87959361_ses-1_task-restEC_eeg.bdf'
hsub_87959409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959409\ses-1\eeg\sub-87959409_ses-1_task-restEC_eeg.bdf'
hsub_87959545 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959545\ses-1\eeg\sub-87959545_ses-1_task-restEC_eeg.bdf'
hsub_87959589 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959589\ses-1\eeg\sub-87959589_ses-1_task-restEC_eeg.bdf'
hsub_87959633 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959633\ses-1\eeg\sub-87959633_ses-1_task-restEC_eeg.bdf'
hsub_87959721 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959721\ses-1\eeg\sub-87959721_ses-1_task-restEC_eeg.bdf'
hsub_87959765 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959765\ses-1\eeg\sub-87959765_ses-1_task-restEC_eeg.bdf'
hsub_87959813 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959813\ses-1\eeg\sub-87959813_ses-1_task-restEC_eeg.bdf'
hsub_87959857 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959857\ses-1\eeg\sub-87959857_ses-1_task-restEC_eeg.bdf'
hsub_87959861 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959861\ses-1\eeg\sub-87959861_ses-1_task-restEC_eeg.bdf'
hsub_87959905 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959905\ses-1\eeg\sub-87959905_ses-1_task-restEC_eeg.bdf'
hsub_87959949 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959949\ses-1\eeg\sub-87959949_ses-1_task-restEC_eeg.bdf'
hsub_87959993 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87959993\ses-1\eeg\sub-87959993_ses-1_task-restEC_eeg.bdf'
hsub_87960081 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960081\ses-1\eeg\sub-87960081_ses-1_task-restEC_eeg.bdf'
hsub_87960125 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960125\ses-1\eeg\sub-87960125_ses-1_task-restEC_eeg.bdf'
hsub_87960169 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960169\ses-1\eeg\sub-87960169_ses-1_task-restEC_eeg.bdf'
hsub_87960221 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960221\ses-1\eeg\sub-87960221_ses-1_task-restEC_eeg.bdf'
hsub_87960265 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960265\ses-1\eeg\sub-87960265_ses-1_task-restEC_eeg.bdf'
hsub_87960309 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960309\ses-1\eeg\sub-87960309_ses-1_task-restEC_eeg.bdf'
hsub_87960353 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960353\ses-1\eeg\sub-87960353_ses-1_task-restEC_eeg.bdf'
hsub_87960397 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960397\ses-1\eeg\sub-87960397_ses-1_task-restEC_eeg.bdf'
hsub_87960401 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960401\ses-1\eeg\sub-87960401_ses-1_task-restEC_eeg.bdf'
hsub_87960485 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960485\ses-1\eeg\sub-87960485_ses-1_task-restEC_eeg.bdf'
hsub_87960529 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960529\ses-1\eeg\sub-87960529_ses-1_task-restEC_eeg.bdf'
hsub_87960573 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960573\ses-1\eeg\sub-87960573_ses-1_task-restEC_eeg.bdf'
hsub_87960581 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960581\ses-1\eeg\sub-87960581_ses-1_task-restEC_eeg.bdf'
hsub_87960625 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960625\ses-1\eeg\sub-87960625_ses-1_task-restEC_eeg.bdf'
hsub_87960669 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960669\ses-1\eeg\sub-87960669_ses-1_task-restEC_eeg.bdf'
hsub_87960713 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960713\ses-1\eeg\sub-87960713_ses-1_task-restEC_eeg.bdf'
hsub_87960757 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960757\ses-1\eeg\sub-87960757_ses-1_task-restEC_eeg.bdf'
hsub_87960801 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960801\ses-1\eeg\sub-87960801_ses-1_task-restEC_eeg.bdf'
hsub_87960845 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960845\ses-1\eeg\sub-87960845_ses-1_task-restEC_eeg.bdf'
hsub_87960889 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960889\ses-1\eeg\sub-87960889_ses-1_task-restEC_eeg.bdf'
hsub_87960933 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960933\ses-1\eeg\sub-87960933_ses-1_task-restEC_eeg.bdf'
hsub_87960977 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960977\ses-1\eeg\sub-87960977_ses-1_task-restEC_eeg.bdf'
hsub_87960985 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87960985\ses-1\eeg\sub-87960985_ses-1_task-restEC_eeg.bdf'
hsub_87961029 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961029\ses-1\eeg\sub-87961029_ses-1_task-restEC_eeg.bdf'
hsub_87961073 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961073\ses-1\eeg\sub-87961073_ses-1_task-restEC_eeg.bdf'
hsub_87961117 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961117\ses-1\eeg\sub-87961117_ses-1_task-restEC_eeg.bdf'
hsub_87961161 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961161\ses-1\eeg\sub-87961161_ses-1_task-restEC_eeg.bdf'
hsub_87961205 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961205\ses-1\eeg\sub-87961205_ses-1_task-restEC_eeg.bdf'
hsub_87961249 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961249\ses-1\eeg\sub-87961249_ses-1_task-restEC_eeg.bdf'
hsub_87961293 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961293\ses-1\eeg\sub-87961293_ses-1_task-restEC_eeg.bdf'
hsub_87961337 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961337\ses-1\eeg\sub-87961337_ses-1_task-restEC_eeg.bdf'
hsub_87961341 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961341\ses-1\eeg\sub-87961341_ses-1_task-restEC_eeg.bdf'
hsub_87961389 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961389\ses-1\eeg\sub-87961389_ses-1_task-restEC_eeg.bdf'
hsub_87961433 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961433\ses-1\eeg\sub-87961433_ses-1_task-restEC_eeg.bdf'
hsub_87961477 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961477\ses-1\eeg\sub-87961477_ses-1_task-restEC_eeg.bdf'
hsub_87961521 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961521\ses-1\eeg\sub-87961521_ses-1_task-restEC_eeg.bdf'
hsub_87961653 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961653\ses-1\eeg\sub-87961653_ses-1_task-restEC_eeg.bdf'
hsub_87961697 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961697\ses-1\eeg\sub-87961697_ses-1_task-restEC_eeg.bdf'
hsub_87961701 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961701\ses-1\eeg\sub-87961701_ses-1_task-restEC_eeg.bdf'
hsub_87961797 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961797\ses-1\eeg\sub-87961797_ses-1_task-restEC_eeg.bdf'
hsub_87961841 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961841\ses-1\eeg\sub-87961841_ses-1_task-restEC_eeg.bdf'
hsub_87961885 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961885\ses-1\eeg\sub-87961885_ses-1_task-restEC_eeg.bdf'
hsub_87961929 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961929\ses-1\eeg\sub-87961929_ses-1_task-restEC_eeg.bdf'
hsub_87961973 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87961973\ses-1\eeg\sub-87961973_ses-1_task-restEC_eeg.bdf'
hsub_87962017 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962017\ses-1\eeg\sub-87962017_ses-1_task-restEC_eeg.bdf'
hsub_87962065 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962065\ses-1\eeg\sub-87962065_ses-1_task-restEC_eeg.bdf'
hsub_87962245 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962245\ses-1\eeg\sub-87962245_ses-1_task-restEC_eeg.bdf'
hsub_87962289 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962289\ses-1\eeg\sub-87962289_ses-1_task-restEC_eeg.bdf'
hsub_87962333 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962333\ses-1\eeg\sub-87962333_ses-1_task-restEC_eeg.bdf'
hsub_87962377 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962377\ses-1\eeg\sub-87962377_ses-1_task-restEC_eeg.bdf'
hsub_87962381 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962381\ses-1\eeg\sub-87962381_ses-1_task-restEC_eeg.bdf'
hsub_87962425 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962425\ses-1\eeg\sub-87962425_ses-1_task-restEC_eeg.bdf'
hsub_87962469 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962469\ses-1\eeg\sub-87962469_ses-1_task-restEC_eeg.bdf'
hsub_87962513 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962513\ses-1\eeg\sub-87962513_ses-1_task-restEC_eeg.bdf'
hsub_87962605 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962605\ses-1\eeg\sub-87962605_ses-1_task-restEC_eeg.bdf'
hsub_87962649 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962649\ses-1\eeg\sub-87962649_ses-1_task-restEC_eeg.bdf'
hsub_87962693 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962693\ses-1\eeg\sub-87962693_ses-1_task-restEC_eeg.bdf'
hsub_87962873 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962873\ses-1\eeg\sub-87962873_ses-1_task-restEC_eeg.bdf'
hsub_87962917 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962917\ses-1\eeg\sub-87962917_ses-1_task-restEC_eeg.bdf'
hsub_87962961 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\Healthy\sub-87962961\ses-1\eeg\sub-87962961_ses-1_task-restEC_eeg.bdf'

msub_87999321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-87999321\ses-1\eeg\sub-87999321_ses-1_task-restEC_eeg.bdf'
msub_88000181 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000181\ses-1\eeg\sub-88000181_ses-1_task-restEC_eeg.bdf'
msub_88000313 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000313\ses-1\eeg\sub-88000313_ses-1_task-restEC_eeg.bdf'
msub_88000489 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000489\ses-1\eeg\sub-88000489_ses-1_task-restEC_eeg.bdf'
msub_88000533 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000533\ses-1\eeg\sub-88000533_ses-1_task-restEC_eeg.bdf'
msub_88001661 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88001661\ses-1\eeg\sub-88001661_ses-1_task-restEC_eeg.bdf'
msub_88002789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88002789\ses-1\eeg\sub-88002789_ses-1_task-restEC_eeg.bdf'
msub_88003869 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88003869\ses-1\eeg\sub-88003869_ses-1_task-restEC_eeg.bdf'
msub_88004853 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88004853\ses-1\eeg\sub-88004853_ses-1_task-restEC_eeg.bdf'
msub_88005849 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88005849\ses-1\eeg\sub-88005849_ses-1_task-restEC_eeg.bdf'
msub_88005941 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88005941\ses-1\eeg\sub-88005941_ses-1_task-restEC_eeg.bdf'
msub_88005985 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88005985\ses-1\eeg\sub-88005985_ses-1_task-restEC_eeg.bdf'
msub_88006161 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006161\ses-1\eeg\sub-88006161_ses-1_task-restEC_eeg.bdf'
msub_88006209 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006209\ses-1\eeg\sub-88006209_ses-1_task-restEC_eeg.bdf'
msub_88006477 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006477\ses-1\eeg\sub-88006477_ses-1_task-restEC_eeg.bdf'
msub_88008321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88008321\ses-1\eeg\sub-88008321_ses-1_task-restEC_eeg.bdf'
msub_88008681 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88008681\ses-1\eeg\sub-88008681_ses-1_task-restEC_eeg.bdf'
msub_88009901 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88009901\ses-1\eeg\sub-88009901_ses-1_task-restEC_eeg.bdf'
msub_88010033 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010033\ses-1\eeg\sub-88010033_ses-1_task-restEC_eeg.bdf'
msub_88010709 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010709\ses-1\eeg\sub-88010709_ses-1_task-restEC_eeg.bdf'
msub_88010753 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010753\ses-1\eeg\sub-88010753_ses-1_task-restEC_eeg.bdf'
msub_88010929 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010929\ses-1\eeg\sub-88010929_ses-1_task-restEC_eeg.bdf'
msub_88010981 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010981\ses-1\eeg\sub-88010981_ses-1_task-restEC_eeg.bdf'
msub_88011113 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88011113\ses-1\eeg\sub-88011113_ses-1_task-restEC_eeg.bdf'
msub_88011833 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88011833\ses-1\eeg\sub-88011833_ses-1_task-restEC_eeg.bdf'
msub_88012053 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012053\ses-1\eeg\sub-88012053_ses-1_task-restEC_eeg.bdf'
msub_88012461 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012461\ses-1\eeg\sub-88012461_ses-1_task-restEC_eeg.bdf'
msub_88012817 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012817\ses-1\eeg\sub-88012817_ses-1_task-restEC_eeg.bdf'
msub_88013177 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88013177\ses-1\eeg\sub-88013177_ses-1_task-restEC_eeg.bdf'
msub_88013813 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88013813\ses-1\eeg\sub-88013813_ses-1_task-restEC_eeg.bdf'
msub_88013905 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88013905\ses-1\eeg\sub-88013905_ses-1_task-restEC_eeg.bdf'
msub_88017317 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017317\ses-1\eeg\sub-88017317_ses-1_task-restEC_eeg.bdf'
msub_88017409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017409\ses-1\eeg\sub-88017409_ses-1_task-restEC_eeg.bdf'
msub_88017765 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017765\ses-1\eeg\sub-88017765_ses-1_task-restEC_eeg.bdf'
msub_88019569 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88019569\ses-1\eeg\sub-88019569_ses-1_task-restEC_eeg.bdf'
msub_88020381 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020381\ses-1\eeg\sub-88020381_ses-1_task-restEC_eeg.bdf'
msub_88020557 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020557\ses-1\eeg\sub-88020557_ses-1_task-restEC_eeg.bdf'
msub_88020737 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020737\ses-1\eeg\sub-88020737_ses-1_task-restEC_eeg.bdf'
msub_88020917 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020917\ses-1\eeg\sub-88020917_ses-1_task-restEC_eeg.bdf'
msub_88021101 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88021101\ses-1\eeg\sub-88021101_ses-1_task-restEC_eeg.bdf'
msub_88021321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88021321\ses-1\eeg\sub-88021321_ses-1_task-restEC_eeg.bdf'
msub_88022089 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88022089\ses-1\eeg\sub-88022089_ses-1_task-restEC_eeg.bdf'
msub_88022765 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88022765\ses-1\eeg\sub-88022765_ses-1_task-restEC_eeg.bdf'
msub_88023125 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023125\ses-1\eeg\sub-88023125_ses-1_task-restEC_eeg.bdf'
msub_88023485 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023485\ses-1\eeg\sub-88023485_ses-1_task-restEC_eeg.bdf'
msub_88023529 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023529\ses-1\eeg\sub-88023529_ses-1_task-restEC_eeg.bdf'
msub_88024697 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88024697\ses-1\eeg\sub-88024697_ses-1_task-restEC_eeg.bdf'
msub_88024789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88024789\ses-1\eeg\sub-88024789_ses-1_task-restEC_eeg.bdf'
msub_88025057 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025057\ses-1\eeg\sub-88025057_ses-1_task-restEC_eeg.bdf'
msub_88025061 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025061\ses-1\eeg\sub-88025061_ses-1_task-restEC_eeg.bdf'
msub_88025281 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025281\ses-1\eeg\sub-88025281_ses-1_task-restEC_eeg.bdf'
msub_88025685 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025685\ses-1\eeg\sub-88025685_ses-1_task-restEC_eeg.bdf'
msub_88026005 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026005\ses-1\eeg\sub-88026005_ses-1_task-restEC_eeg.bdf'
msub_88026409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026409\ses-1\eeg\sub-88026409_ses-1_task-restEC_eeg.bdf'
msub_88026769 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026769\ses-1\eeg\sub-88026769_ses-1_task-restEC_eeg.bdf'
msub_88026857 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026857\ses-1\eeg\sub-88026857_ses-1_task-restEC_eeg.bdf'
msub_88027173 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88027173\ses-1\eeg\sub-88027173_ses-1_task-restEC_eeg.bdf'
msub_88028253 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88028253\ses-1\eeg\sub-88028253_ses-1_task-restEC_eeg.bdf'
msub_88029645 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029645\ses-1\eeg\sub-88029645_ses-1_task-restEC_eeg.bdf'
msub_88029777 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029777\ses-1\eeg\sub-88029777_ses-1_task-restEC_eeg.bdf'
msub_88029789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029789\ses-1\eeg\sub-88029789_ses-1_task-restEC_eeg.bdf'
msub_88029833 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029833\ses-1\eeg\sub-88029833_ses-1_task-restEC_eeg.bdf'
msub_88030549 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88030549\ses-1\eeg\sub-88030549_ses-1_task-restEC_eeg.bdf'
msub_88030641 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88030641\ses-1\eeg\sub-88030641_ses-1_task-restEC_eeg.bdf'
msub_88032621 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88032621\ses-1\eeg\sub-88032621_ses-1_task-restEC_eeg.bdf'
msub_88033201 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88033201\ses-1\eeg\sub-88033201_ses-1_task-restEC_eeg.bdf'
msub_88034645 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88034645\ses-1\eeg\sub-88034645_ses-1_task-restEC_eeg.bdf'
msub_88035049 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035049\ses-1\eeg\sub-88035049_ses-1_task-restEC_eeg.bdf'
msub_88035501 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035501\ses-1\eeg\sub-88035501_ses-1_task-restEC_eeg.bdf'
msub_88035589 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035589\ses-1\eeg\sub-88035589_ses-1_task-restEC_eeg.bdf'
msub_88035677 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035677\ses-1\eeg\sub-88035677_ses-1_task-restEC_eeg.bdf'
msub_88036037 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88036037\ses-1\eeg\sub-88036037_ses-1_task-restEC_eeg.bdf'
msub_88036217 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88036217\ses-1\eeg\sub-88036217_ses-1_task-restEC_eeg.bdf'
msub_88038069 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88038069\ses-1\eeg\sub-88038069_ses-1_task-restEC_eeg.bdf'
msub_88039057 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88039057\ses-1\eeg\sub-88039057_ses-1_task-restEC_eeg.bdf'
msub_88039417 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88039417\ses-1\eeg\sub-88039417_ses-1_task-restEC_eeg.bdf'
msub_88039773 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88039773\ses-1\eeg\sub-88039773_ses-1_task-restEC_eeg.bdf'
msub_88041665 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88041665\ses-1\eeg\sub-88041665_ses-1_task-restEC_eeg.bdf'
msub_88042749 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88042749\ses-1\eeg\sub-88042749_ses-1_task-restEC_eeg.bdf'
msub_88042837 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88042837\ses-1\eeg\sub-88042837_ses-1_task-restEC_eeg.bdf'
msub_88043021 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043021\ses-1\eeg\sub-88043021_ses-1_task-restEC_eeg.bdf'
msub_88043065 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043065\ses-1\eeg\sub-88043065_ses-1_task-restEC_eeg.bdf'
msub_88043381 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043381\ses-1\eeg\sub-88043381_ses-1_task-restEC_eeg.bdf'
msub_88043873 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043873\ses-1\eeg\sub-88043873_ses-1_task-restEC_eeg.bdf'
msub_88044501 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88044501\ses-1\eeg\sub-88044501_ses-1_task-restEC_eeg.bdf'
msub_88044545 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88044545\ses-1\eeg\sub-88044545_ses-1_task-restEC_eeg.bdf'
msub_88044681 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88044681\ses-1\eeg\sub-88044681_ses-1_task-restEC_eeg.bdf'
msub_88045085 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045085\ses-1\eeg\sub-88045085_ses-1_task-restEC_eeg.bdf'
msub_88045353 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045353\ses-1\eeg\sub-88045353_ses-1_task-restEC_eeg.bdf'
msub_88045713 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045713\ses-1\eeg\sub-88045713_ses-1_task-restEC_eeg.bdf'
msub_88045809 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045809\ses-1\eeg\sub-88045809_ses-1_task-restEC_eeg.bdf'
msub_88046257 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88046257\ses-1\eeg\sub-88046257_ses-1_task-restEC_eeg.bdf'
msub_88062545 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88062545\ses-1\eeg\sub-88062545_ses-1_task-restEC_eeg.bdf'
msub_87999321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-87999321\ses-1\eeg\sub-87999321_ses-1_task-restEC_eeg.bdf'
msub_88000181 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000181\ses-1\eeg\sub-88000181_ses-1_task-restEC_eeg.bdf'
msub_88000313 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000313\ses-1\eeg\sub-88000313_ses-1_task-restEC_eeg.bdf'
msub_88000489 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000489\ses-1\eeg\sub-88000489_ses-1_task-restEC_eeg.bdf'
msub_88000533 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88000533\ses-1\eeg\sub-88000533_ses-1_task-restEC_eeg.bdf'
msub_88001661 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88001661\ses-1\eeg\sub-88001661_ses-1_task-restEC_eeg.bdf'
msub_88002789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88002789\ses-1\eeg\sub-88002789_ses-1_task-restEC_eeg.bdf'
msub_88003869 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88003869\ses-1\eeg\sub-88003869_ses-1_task-restEC_eeg.bdf'
msub_88004853 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88004853\ses-1\eeg\sub-88004853_ses-1_task-restEC_eeg.bdf'
msub_88005849 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88005849\ses-1\eeg\sub-88005849_ses-1_task-restEC_eeg.bdf'
msub_88005941 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88005941\ses-1\eeg\sub-88005941_ses-1_task-restEC_eeg.bdf'
msub_88005985 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88005985\ses-1\eeg\sub-88005985_ses-1_task-restEC_eeg.bdf'
msub_88006161 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006161\ses-1\eeg\sub-88006161_ses-1_task-restEC_eeg.bdf'
msub_88006161 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006161\ses-2\eeg\sub-88006161_ses-2_task-restEC_eeg.bdf'
msub_88006209 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006209\ses-1\eeg\sub-88006209_ses-1_task-restEC_eeg.bdf'
msub_88006477 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88006477\ses-1\eeg\sub-88006477_ses-1_task-restEC_eeg.bdf'
msub_88008321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88008321\ses-1\eeg\sub-88008321_ses-1_task-restEC_eeg.bdf'
msub_88008681 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88008681\ses-1\eeg\sub-88008681_ses-1_task-restEC_eeg.bdf'
msub_88009901 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88009901\ses-1\eeg\sub-88009901_ses-1_task-restEC_eeg.bdf'
msub_88009901 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88009901\ses-2\eeg\sub-88009901_ses-2_task-restEC_eeg.bdf'
msub_88010033 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010033\ses-1\eeg\sub-88010033_ses-1_task-restEC_eeg.bdf'
msub_88010709 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010709\ses-1\eeg\sub-88010709_ses-1_task-restEC_eeg.bdf'
msub_88010753 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010753\ses-1\eeg\sub-88010753_ses-1_task-restEC_eeg.bdf'
msub_88010929 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010929\ses-1\eeg\sub-88010929_ses-1_task-restEC_eeg.bdf'
msub_88010981 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010981\ses-1\eeg\sub-88010981_ses-1_task-restEC_eeg.bdf'
msub_88010981 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88010981\ses-2\eeg\sub-88010981_ses-2_task-restEC_eeg.bdf'
msub_88011113 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88011113\ses-1\eeg\sub-88011113_ses-1_task-restEC_eeg.bdf'
msub_88011833 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88011833\ses-1\eeg\sub-88011833_ses-1_task-restEC_eeg.bdf'
msub_88012053 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012053\ses-1\eeg\sub-88012053_ses-1_task-restEC_eeg.bdf'
msub_88012461 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012461\ses-1\eeg\sub-88012461_ses-1_task-restEC_eeg.bdf'
msub_88012461 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012461\ses-2\eeg\sub-88012461_ses-2_task-restEC_eeg.bdf'
msub_88012817 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88012817\ses-1\eeg\sub-88012817_ses-1_task-restEC_eeg.bdf'
msub_88013177 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88013177\ses-1\eeg\sub-88013177_ses-1_task-restEC_eeg.bdf'
msub_88013813 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88013813\ses-1\eeg\sub-88013813_ses-1_task-restEC_eeg.bdf'
msub_88013905 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88013905\ses-1\eeg\sub-88013905_ses-1_task-restEC_eeg.bdf'
msub_88017317 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017317\ses-1\eeg\sub-88017317_ses-1_task-restEC_eeg.bdf'
msub_88017409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017409\ses-1\eeg\sub-88017409_ses-1_task-restEC_eeg.bdf'
msub_88017409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017409\ses-2\eeg\sub-88017409_ses-2_task-restEC_eeg.bdf'
msub_88017765 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88017765\ses-1\eeg\sub-88017765_ses-1_task-restEC_eeg.bdf'
msub_88019569 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88019569\ses-1\eeg\sub-88019569_ses-1_task-restEC_eeg.bdf'
msub_88020381 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020381\ses-1\eeg\sub-88020381_ses-1_task-restEC_eeg.bdf'
msub_88020557 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020557\ses-1\eeg\sub-88020557_ses-1_task-restEC_eeg.bdf'
msub_88020737 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020737\ses-1\eeg\sub-88020737_ses-1_task-restEC_eeg.bdf'
msub_88020917 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88020917\ses-1\eeg\sub-88020917_ses-1_task-restEC_eeg.bdf'
msub_88021101 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88021101\ses-1\eeg\sub-88021101_ses-1_task-restEC_eeg.bdf'
msub_88021321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88021321\ses-1\eeg\sub-88021321_ses-1_task-restEC_eeg.bdf'
msub_88022089 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88022089\ses-1\eeg\sub-88022089_ses-1_task-restEC_eeg.bdf'
msub_88022089 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88022089\ses-2\eeg\sub-88022089_ses-2_task-restEC_eeg.bdf'
msub_88022133 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88022133\ses-2\eeg\sub-88022133_ses-2_task-restEC_eeg.bdf'
msub_88022765 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88022765\ses-1\eeg\sub-88022765_ses-1_task-restEC_eeg.bdf'
msub_88023125 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023125\ses-1\eeg\sub-88023125_ses-1_task-restEC_eeg.bdf'
msub_88023125 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023125\ses-2\eeg\sub-88023125_ses-2_task-restEC_eeg.bdf'
msub_88023485 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023485\ses-1\eeg\sub-88023485_ses-1_task-restEC_eeg.bdf'
msub_88023529 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88023529\ses-1\eeg\sub-88023529_ses-1_task-restEC_eeg.bdf'
msub_88024697 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88024697\ses-1\eeg\sub-88024697_ses-1_task-restEC_eeg.bdf'
msub_88024789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88024789\ses-1\eeg\sub-88024789_ses-1_task-restEC_eeg.bdf'
msub_88025057 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025057\ses-1\eeg\sub-88025057_ses-1_task-restEC_eeg.bdf'
msub_88025061 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025061\ses-1\eeg\sub-88025061_ses-1_task-restEC_eeg.bdf'
msub_88025281 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025281\ses-1\eeg\sub-88025281_ses-1_task-restEC_eeg.bdf'
msub_88025685 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88025685\ses-1\eeg\sub-88025685_ses-1_task-restEC_eeg.bdf'
msub_88026005 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026005\ses-1\eeg\sub-88026005_ses-1_task-restEC_eeg.bdf'
msub_88026321 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026321\ses-2\eeg\sub-88026321_ses-2_task-restEC_eeg.bdf'
msub_88026409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026409\ses-1\eeg\sub-88026409_ses-1_task-restEC_eeg.bdf'
msub_88026769 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026769\ses-1\eeg\sub-88026769_ses-1_task-restEC_eeg.bdf'
msub_88026857 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88026857\ses-1\eeg\sub-88026857_ses-1_task-restEC_eeg.bdf'
msub_88027173 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88027173\ses-1\eeg\sub-88027173_ses-1_task-restEC_eeg.bdf'
msub_88028253 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88028253\ses-1\eeg\sub-88028253_ses-1_task-restEC_eeg.bdf'
msub_88029645 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029645\ses-1\eeg\sub-88029645_ses-1_task-restEC_eeg.bdf'
msub_88029777 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029777\ses-1\eeg\sub-88029777_ses-1_task-restEC_eeg.bdf'
msub_88029789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029789\ses-1\eeg\sub-88029789_ses-1_task-restEC_eeg.bdf'
msub_88029833 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88029833\ses-1\eeg\sub-88029833_ses-1_task-restEC_eeg.bdf'
msub_88030549 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88030549\ses-1\eeg\sub-88030549_ses-1_task-restEC_eeg.bdf'
msub_88030641 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88030641\ses-1\eeg\sub-88030641_ses-1_task-restEC_eeg.bdf'
msub_88032621 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88032621\ses-1\eeg\sub-88032621_ses-1_task-restEC_eeg.bdf'
msub_88033201 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88033201\ses-1\eeg\sub-88033201_ses-1_task-restEC_eeg.bdf'
msub_88034645 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88034645\ses-1\eeg\sub-88034645_ses-1_task-restEC_eeg.bdf'
msub_88035049 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035049\ses-1\eeg\sub-88035049_ses-1_task-restEC_eeg.bdf'
msub_88035501 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035501\ses-1\eeg\sub-88035501_ses-1_task-restEC_eeg.bdf'
msub_88035589 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035589\ses-1\eeg\sub-88035589_ses-1_task-restEC_eeg.bdf'
msub_88035677 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88035677\ses-1\eeg\sub-88035677_ses-1_task-restEC_eeg.bdf'
msub_88036037 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88036037\ses-1\eeg\sub-88036037_ses-1_task-restEC_eeg.bdf'
msub_88036217 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88036217\ses-1\eeg\sub-88036217_ses-1_task-restEC_eeg.bdf'
msub_88038069 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88038069\ses-1\eeg\sub-88038069_ses-1_task-restEC_eeg.bdf'
msub_88039057 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88039057\ses-1\eeg\sub-88039057_ses-1_task-restEC_eeg.bdf'
msub_88039417 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88039417\ses-1\eeg\sub-88039417_ses-1_task-restEC_eeg.bdf'
msub_88039773 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88039773\ses-1\eeg\sub-88039773_ses-1_task-restEC_eeg.bdf'
msub_88041397 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88041397\ses-2\eeg\sub-88041397_ses-2_task-restEC_eeg.bdf'
msub_88041665 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88041665\ses-1\eeg\sub-88041665_ses-1_task-restEC_eeg.bdf'
msub_88042749 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88042749\ses-1\eeg\sub-88042749_ses-1_task-restEC_eeg.bdf'
msub_88042837 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88042837\ses-1\eeg\sub-88042837_ses-1_task-restEC_eeg.bdf'
msub_88043021 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043021\ses-1\eeg\sub-88043021_ses-1_task-restEC_eeg.bdf'
msub_88043065 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043065\ses-1\eeg\sub-88043065_ses-1_task-restEC_eeg.bdf'
msub_88043381 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043381\ses-1\eeg\sub-88043381_ses-1_task-restEC_eeg.bdf'
msub_88043873 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88043873\ses-1\eeg\sub-88043873_ses-1_task-restEC_eeg.bdf'
msub_88044501 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88044501\ses-1\eeg\sub-88044501_ses-1_task-restEC_eeg.bdf'
msub_88044545 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88044545\ses-1\eeg\sub-88044545_ses-1_task-restEC_eeg.bdf'
msub_88044681 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88044681\ses-1\eeg\sub-88044681_ses-1_task-restEC_eeg.bdf'
msub_88045085 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045085\ses-1\eeg\sub-88045085_ses-1_task-restEC_eeg.bdf'
msub_88045353 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045353\ses-1\eeg\sub-88045353_ses-1_task-restEC_eeg.bdf'
msub_88045713 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045713\ses-1\eeg\sub-88045713_ses-1_task-restEC_eeg.bdf'
msub_88045713 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045713\ses-2\eeg\sub-88045713_ses-2_task-restEC_eeg.bdf'
msub_88045809 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88045809\ses-1\eeg\sub-88045809_ses-1_task-restEC_eeg.bdf'
msub_88046257 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88046257\ses-1\eeg\sub-88046257_ses-1_task-restEC_eeg.bdf'
msub_88062545 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDD\sub-88062545\ses-1\eeg\sub-88062545_ses-1_task-restEC_eeg.bdf'


htsub_87963053 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963053\ses-1\eeg\sub-87963053_ses-1_task-restEC_eeg.bdf'
htsub_87963145 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963145\ses-1\eeg\sub-87963145_ses-1_task-restEC_eeg.bdf'
htsub_87963233 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963233\ses-1\eeg\sub-87963233_ses-1_task-restEC_eeg.bdf'
htsub_87963277 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963277\ses-1\eeg\sub-87963277_ses-1_task-restEC_eeg.bdf'
htsub_87963457 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963457\ses-1\eeg\sub-87963457_ses-1_task-restEC_eeg.bdf'
htsub_87963461 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963461\ses-1\eeg\sub-87963461_ses-1_task-restEC_eeg.bdf'
htsub_87963505 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963505\ses-1\eeg\sub-87963505_ses-1_task-restEC_eeg.bdf'
htsub_87963821 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963821\ses-1\eeg\sub-87963821_ses-1_task-restEC_eeg.bdf'
htsub_87963909 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963909\ses-1\eeg\sub-87963909_ses-1_task-restEC_eeg.bdf'
htsub_87963953 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963953\ses-1\eeg\sub-87963953_ses-1_task-restEC_eeg.bdf'
htsub_87963997 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87963997\ses-1\eeg\sub-87963997_ses-1_task-restEC_eeg.bdf'
htsub_87964041 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964041\ses-1\eeg\sub-87964041_ses-1_task-restEC_eeg.bdf'
htsub_87964085 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964085\ses-1\eeg\sub-87964085_ses-1_task-restEC_eeg.bdf'
htsub_87964129 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964129\ses-1\eeg\sub-87964129_ses-1_task-restEC_eeg.bdf'
htsub_87964173 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964173\ses-1\eeg\sub-87964173_ses-1_task-restEC_eeg.bdf'
htsub_87964181 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964181\ses-1\eeg\sub-87964181_ses-1_task-restEC_eeg.bdf'
htsub_87964225 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964225\ses-1\eeg\sub-87964225_ses-1_task-restEC_eeg.bdf'
htsub_87964269 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964269\ses-1\eeg\sub-87964269_ses-1_task-restEC_eeg.bdf'
htsub_87964357 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964357\ses-1\eeg\sub-87964357_ses-1_task-restEC_eeg.bdf'
htsub_87964401 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964401\ses-1\eeg\sub-87964401_ses-1_task-restEC_eeg.bdf'
htsub_87964445 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964445\ses-1\eeg\sub-87964445_ses-1_task-restEC_eeg.bdf'
htsub_87964489 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964489\ses-1\eeg\sub-87964489_ses-1_task-restEC_eeg.bdf'
htsub_87964533 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964533\ses-1\eeg\sub-87964533_ses-1_task-restEC_eeg.bdf'
htsub_87964577 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964577\ses-1\eeg\sub-87964577_ses-1_task-restEC_eeg.bdf'
htsub_87964585 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964585\ses-1\eeg\sub-87964585_ses-1_task-restEC_eeg.bdf'
htsub_87964761 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87964761\ses-1\eeg\sub-87964761_ses-1_task-restEC_eeg.bdf'
htsub_87965209 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87965209\ses-1\eeg\sub-87965209_ses-1_task-restEC_eeg.bdf'
htsub_87965297 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87965297\ses-1\eeg\sub-87965297_ses-1_task-restEC_eeg.bdf'
htsub_87965705 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87965705\ses-1\eeg\sub-87965705_ses-1_task-restEC_eeg.bdf'
htsub_87966069 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87966069\ses-1\eeg\sub-87966069_ses-1_task-restEC_eeg.bdf'
htsub_87966113 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87966113\ses-1\eeg\sub-87966113_ses-1_task-restEC_eeg.bdf'
htsub_87970521 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87970521\ses-1\eeg\sub-87970521_ses-1_task-restEC_eeg.bdf'
htsub_87971285 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87971285\ses-1\eeg\sub-87971285_ses-1_task-restEC_eeg.bdf'
htsub_87971381 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87971381\ses-1\eeg\sub-87971381_ses-1_task-restEC_eeg.bdf'
htsub_87974617 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87974617\ses-1\eeg\sub-87974617_ses-1_task-restEC_eeg.bdf'
htsub_87974621 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87974621\ses-1\eeg\sub-87974621_ses-1_task-restEC_eeg.bdf'
htsub_87974665 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87974665\ses-1\eeg\sub-87974665_ses-1_task-restEC_eeg.bdf'
htsub_87974709 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87974709\ses-1\eeg\sub-87974709_ses-1_task-restEC_eeg.bdf'
htsub_87974841 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87974841\ses-1\eeg\sub-87974841_ses-1_task-restEC_eeg.bdf'
htsub_87974973 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87974973\ses-1\eeg\sub-87974973_ses-1_task-restEC_eeg.bdf'
htsub_87976193 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87976193\ses-1\eeg\sub-87976193_ses-1_task-restEC_eeg.bdf'
htsub_87976369 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87976369\ses-1\eeg\sub-87976369_ses-1_task-restEC_eeg.bdf'
htsub_87976413 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87976413\ses-1\eeg\sub-87976413_ses-1_task-restEC_eeg.bdf'
htsub_87976457 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\HealthyTesting\sub-87976457\ses-1\eeg\sub-87976457_ses-1_task-restEC_eeg.bdf'


mtsub_88046437 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88046437\ses-1\eeg\sub-88046437_ses-1_task-restEC_eeg.bdf'
mtsub_88046665 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88046665\ses-1\eeg\sub-88046665_ses-1_task-restEC_eeg.bdf'
mtsub_88047245 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88047245\ses-1\eeg\sub-88047245_ses-1_task-restEC_eeg.bdf'
mtsub_88047789 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88047789\ses-1\eeg\sub-88047789_ses-1_task-restEC_eeg.bdf'
mtsub_88048817 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88048817\ses-1\eeg\sub-88048817_ses-1_task-restEC_eeg.bdf'
mtsub_88049405 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88049405\ses-1\eeg\sub-88049405_ses-1_task-restEC_eeg.bdf'
mtsub_88049537 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88049537\ses-1\eeg\sub-88049537_ses-1_task-restEC_eeg.bdf'
mtsub_88049857 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88049857\ses-1\eeg\sub-88049857_ses-1_task-restEC_eeg.bdf'
mtsub_88049905 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88049905\ses-1\eeg\sub-88049905_ses-1_task-restEC_eeg.bdf'
mtsub_88050713 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88050713\ses-1\eeg\sub-88050713_ses-1_task-restEC_eeg.bdf'
mtsub_88052013 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88052013\ses-1\eeg\sub-88052013_ses-1_task-restEC_eeg.bdf'
mtsub_88052061 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88052061\ses-1\eeg\sub-88052061_ses-1_task-restEC_eeg.bdf'
mtsub_88052329 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88052329\ses-1\eeg\sub-88052329_ses-1_task-restEC_eeg.bdf'
mtsub_88053317 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88053317\ses-1\eeg\sub-88053317_ses-1_task-restEC_eeg.bdf'
mtsub_88053997 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88053997\ses-1\eeg\sub-88053997_ses-1_task-restEC_eeg.bdf'
mtsub_88054313 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88054313\ses-1\eeg\sub-88054313_ses-1_task-restEC_eeg.bdf'
mtsub_88054357 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88054357\ses-1\eeg\sub-88054357_ses-1_task-restEC_eeg.bdf'
mtsub_88054577 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88054577\ses-1\eeg\sub-88054577_ses-1_task-restEC_eeg.bdf'
mtsub_88055749 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88055749\ses-1\eeg\sub-88055749_ses-1_task-restEC_eeg.bdf'
mtsub_88056017 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88056017\ses-1\eeg\sub-88056017_ses-1_task-restEC_eeg.bdf'
mtsub_88057913 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88057913\ses-1\eeg\sub-88057913_ses-1_task-restEC_eeg.bdf'
mtsub_88058229 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88058229\ses-1\eeg\sub-88058229_ses-1_task-restEC_eeg.bdf'
mtsub_88058993 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88058993\ses-1\eeg\sub-88058993_ses-1_task-restEC_eeg.bdf'
mtsub_88059169 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88059169\ses-1\eeg\sub-88059169_ses-1_task-restEC_eeg.bdf'
mtsub_88059261 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88059261\ses-1\eeg\sub-88059261_ses-1_task-restEC_eeg.bdf'
mtsub_88059573 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88059573\ses-1\eeg\sub-88059573_ses-1_task-restEC_eeg.bdf'
mtsub_88059665 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88059665\ses-1\eeg\sub-88059665_ses-1_task-restEC_eeg.bdf'
mtsub_88061061 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88061061\ses-1\eeg\sub-88061061_ses-1_task-restEC_eeg.bdf'
mtsub_88061597 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88061597\ses-1\eeg\sub-88061597_ses-1_task-restEC_eeg.bdf'
mtsub_88061729 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88061729\ses-1\eeg\sub-88061729_ses-1_task-restEC_eeg.bdf'
mtsub_88062141 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88062141\ses-1\eeg\sub-88062141_ses-1_task-restEC_eeg.bdf'
mtsub_88062409 = r'C:\Users\devsi\Downloads\ISEF 2027 Figures\Data\TDBrain\MDDTesting\sub-88062409\ses-1\eeg\sub-88062409_ses-1_task-restEC_eeg.bdf'



healthy_paths = [val for name, val in globals().items() if name.startswith("hsub_")]
mdd_paths = [val for name, val in globals().items() if name.startswith("msub_")]
# Testing paths
healthyt_paths = [
    val for name, val in globals().items()
    if name.startswith("htsub_")
]

mddt_paths = [
    val for name, val in globals().items()
    if name.startswith("mtsub_")
]


cache_file = Path(__file__).resolve().parent / "eeg_features.npz"

if cache_file.exists():

    print("Loading saved features...")

    data = np.load(cache_file)

    X = data["X"]
    y = data["y"]
    Xp = data["Xp"]
    yp = data["yp"]

else:

    print("Extracting features...")

    from Features import FeatureExtraction
    from demographics import DemographicExtraction

    # Training features + demographics
    X_healthy = np.array([
        np.concatenate([
            FeatureExtraction.getFeatures(path),
            DemographicExtraction.getDemographics(path)
        ])
        for path in healthy_paths
    ])

    X_mdd = np.array([
        np.concatenate([
            FeatureExtraction.getFeatures(path),
            DemographicExtraction.getDemographics(path)
        ])
        for path in mdd_paths
    ])

    X = np.vstack((X_healthy, X_mdd))
    y = np.concatenate((np.zeros(len(X_healthy)), np.ones(len(X_mdd))))
    # Testing features + demographics
    Xh_predict = np.array([
        np.concatenate([
            FeatureExtraction.getFeatures(path),
            DemographicExtraction.getDemographics(path)
        ])
        for path in healthyt_paths
    ])

    Xm_predict = np.array([
        np.concatenate([
            FeatureExtraction.getFeatures(path),
            DemographicExtraction.getDemographics(path)
        ])
        for path in mddt_paths
    ])

    Xp = np.vstack((Xh_predict, Xm_predict))
    yp = np.concatenate((np.zeros(len(Xh_predict)), np.ones(len(Xm_predict))))

    # Save corrected features
    np.savez_compressed(
        cache_file,
        X=X,
        y=y,
        Xp=Xp,
        yp=yp
    )

    print("Features saved!")

X_270= np.vstack((X[:, :-2], Xp[: , :-2]))
y_270= np.concatenate((y, yp))

b_pipeline= Pipeline([
    ("scaler", StandardScaler()),
    ("relief", ReliefF(n_features_to_select=500, n_neighbors=10)),
    ("svm", SVC(kernel= "linear", C= 0.01))
])

repeats=10


cv_means=[]
test_accs=[]
test_aucs=[]
all_y_test=[]
all_y_pred=[]

out_dir = Path("split_figures")
out_dir.mkdir(exist_ok=True)

tprs = []
mean_fpr = np.linspace(0, 1, 100)

fig_mean_roc, ax_mean_roc = plt.subplots(figsize=(6, 5), dpi=300)

for seed in range(repeats):
    X_train, X_test, y_train, y_test= train_test_split(
        X_270,
        y_270,
        train_size=194,
        test_size=76,
        stratify= y_270,
        random_state=seed
    )

    model= clone(b_pipeline)

    inner_cv= StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores= cross_val_score(model, X_train, y_train, cv= inner_cv, scoring="accuracy", n_jobs=-1)

    cv_means.append(np.mean(cv_scores))

    model.fit(X_train, y_train)
    y_pred= model.predict(X_test)
    y_scores= model.decision_function(X_test)

    acc= accuracy_score(y_test, y_pred)
    auc= roc_auc_score(y_test, y_scores)

    test_accs.append(acc)
    test_aucs.append(auc)

    all_y_test.extend(y_test)
    all_y_pred.extend(y_pred)

    joblib.dump(model, "SVM_Model" + str(seed) + ".joblib")
                
    fpr, tpr, _ = roc_curve(y_test, y_scores)

    ax_mean_roc.plot(fpr, tpr, color="royalblue", alpha=0.25, lw=1)
    interp_tpr = np.interp(mean_fpr, fpr, tpr)
    interp_tpr[0] = 0.0
    tprs.append(interp_tpr)

    fig_ind_roc, ax_ind_roc = plt.subplots(figsize=(5, 4.5), dpi=150)
    ax_ind_roc.plot(
        fpr, tpr, color="royalblue", lw=2, label=f"AUC = {auc:.4f}"
    )
    ax_ind_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1)
    ax_ind_roc.set_title(f"Split {seed+1:02d} ROC Curve (Acc: {acc*100:.2f}%)")
    ax_ind_roc.set_xlabel("False Positive Rate")
    ax_ind_roc.set_ylabel("True Positive Rate")
    ax_ind_roc.legend(loc="lower right")
    fig_ind_roc.tight_layout()
    fig_ind_roc.savefig(out_dir / f"roc_split_{seed+1:02d}.png")
    plt.close(fig_ind_roc)  # Closes in background so 10 windows don't pop up

    fig_ind_cm, ax_ind_cm = plt.subplots(figsize=(4.5, 4), dpi=150)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Healthy", "MDD"],
        cmap="Blues",
        ax=ax_ind_cm,
        colorbar=False,
    )
    ax_ind_cm.set_title(f"Split {seed+1:02d} Confusion Matrix (n=76)")
    fig_ind_cm.tight_layout()
    fig_ind_cm.savefig(out_dir / f"cm_split_{seed+1:02d}.png")
    plt.close(fig_ind_cm)


    print(
      f"Split {seed+1:02d} | Train 5-Fold CV Acc: {np.mean(cv_scores)*100:.2f}%"
      f" (± {np.std(cv_scores, ddof=1)*100:.2f}%) | Holdout Test Acc (n=76):"
      f" {acc*100:.2f}% | Test AUC: {auc:.4f}"
    )

mean_cv_acc = np.mean(cv_means) * 100
sd_cv_acc = np.std(cv_means, ddof=1) * 100

mean_test_acc = np.mean(test_accs) * 100
sd_test_acc = np.std(test_accs, ddof=1) * 100

mean_test_auc = np.mean(test_aucs)
sd_test_auc = np.std(test_aucs, ddof=1)

print("\n" + "=" * 65)
print(
    f"FINAL RESULTS ACROSS {repeats} RANDOM SPLITS (194 Train / 76 Test)"
)
print("=" * 65)
print(f"Inner 5-Fold CV Accuracy:  {mean_cv_acc:.2f}% ± {sd_cv_acc:.2f}%")
print(f"Holdout Test Accuracy:     {mean_test_acc:.2f}% ± {sd_test_acc:.2f}%")
print(f"Holdout Test ROC-AUC:      {mean_test_auc:.4f} ± {sd_test_auc:.4f}")
print("=" * 65)

print("\nAggregate Classification Report (Across all test splits):")
print(
    classification_report(
        all_y_test, all_y_pred, target_names=["Healthy", "MDD"]
    )
)

##THE FOLLOWING FIGURE CODE WAS MADE WITH GEMINI

mean_tpr = np.mean(tprs, axis=0)
mean_tpr[-1] = 1.0
std_tpr = np.std(tprs, axis=0, ddof=1)

x_diag = [0, 1]
y_diag = [0, 1]
ax_mean_roc.plot(x_diag, y_diag, linestyle="--", color="gray", lw=1.5, label="Chance (0.50)")

ax_mean_roc.plot(
    mean_fpr,
    mean_tpr,
    color="indigo",
    lw=2.5,
    label=f"Mean ROC (AUC = {mean_test_auc:.4f} ± {sd_test_auc:.4f})",
)
ax_mean_roc.fill_between(
    mean_fpr,
    np.maximum(mean_tpr - std_tpr, 0),
    np.minimum(mean_tpr + std_tpr, 1),
    color="indigo",
    alpha=0.15,
    label="± 1 SD (10 Splits)",
)
ax_mean_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
ax_mean_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
ax_mean_roc.set_title(
    "Mean ROC Curve Across 10 Random Splits", fontsize=12, fontweight="bold"
)
ax_mean_roc.legend(loc="lower right", frameon=True)
ax_mean_roc.spines["top"].set_visible(False)
ax_mean_roc.spines["right"].set_visible(False)
fig_mean_roc.tight_layout()
fig_mean_roc.savefig("summary_mean_roc.png", dpi=300)


cm_counts = confusion_matrix(all_y_test, all_y_pred)
cm_perc = confusion_matrix(all_y_test, all_y_pred, normalize="true") * 100

fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5), dpi=300)
im = ax_cm.imshow(cm_perc, cmap="Purples", vmin=0, vmax=100)

for i in range(2):
    for j in range(2):
        color = "white" if cm_perc[i, j] > 50 else "black"
        ax_cm.text(
            j,
            i,
            f"{cm_perc[i, j]:.1f}%\n(n = {cm_counts[i, j]})",
            ha="center",
            va="center",
            color=color,
            fontsize=12,
            fontweight="bold",
        )

ax_cm.set_xticks([0, 1])
ax_cm.set_yticks([0, 1])
ax_cm.set_xticklabels(["Healthy", "MDD"], fontsize=11)
ax_cm.set_yticklabels(["Healthy", "MDD"], fontsize=11)
ax_cm.set_xlabel("Predicted Diagnosis", fontsize=11, fontweight="bold")
ax_cm.set_ylabel("Actual Diagnosis", fontsize=11, fontweight="bold")
ax_cm.set_title(
    f"Aggregate Confusion Matrix (10 Splits)\nAcc: {mean_test_acc:.2f}% ±"
    f" {sd_test_acc:.2f}%",
    fontsize=11.5,
    fontweight="bold",
)
plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04, label="Row %")
fig_cm.tight_layout()
fig_cm.savefig("summary_confusion_matrix.png", dpi=300)


X_train_sel = model.named_steps["relief"].transform(
    model.named_steps["scaler"].transform(X_train)
)
X_test_sel = model.named_steps["relief"].transform(
    model.named_steps["scaler"].transform(X_test)
)

pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_sel)
X_test_2d = pca.transform(X_test_sel)

svm_2d = SVC(kernel="linear", C=0.01)
svm_2d.fit(X_train_2d, y_train)

fig_hp, ax_hp = plt.subplots(figsize=(6.5, 5), dpi=300)

x_min, x_max = X_test_2d[:, 0].min() - 2, X_test_2d[:, 0].max() + 2
y_min, y_max = X_test_2d[:, 1].min() - 2, X_test_2d[:, 1].max() + 2
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300)
)

Z = svm_2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

ax_hp.contourf(
    xx, yy, Z, levels=[-100, 0, 100], colors=["#e6f2ff", "#f3e6ff"], alpha=0.5
)
ax_hp.contour(
    xx,
    yy,
    Z,
    levels=[-1, 0, 1],
    colors=["gray", "black", "gray"],
    linestyles=["--", "-", "--"],
    linewidths=[1.2, 2.2, 1.2],
)

ax_hp.scatter(
    X_test_2d[y_test == 0, 0],
    X_test_2d[y_test == 0, 1],
    c="royalblue",
    edgecolors="k",
    s=55,
    label="Healthy (Test)",
)
ax_hp.scatter(
    X_test_2d[y_test == 1, 0],
    X_test_2d[y_test == 1, 1],
    c="darkorchid",
    edgecolors="k",
    s=55,
    label="MDD (Test)",
)

ax_hp.set_xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)", fontsize=11
)
ax_hp.set_ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)", fontsize=11
)
ax_hp.set_title(
    "Linear SVM Decision Hyperplane & Margins (2D PCA Projection)",
    fontsize=11.5,
    fontweight="bold",
)
ax_mean_roc.set_facecolor("#DADDE4") 
ax_mean_roc.grid(True, color="white", linestyle="-", linewidth=1.1, zorder=0)
ax_mean_roc.set_axisbelow(True)  

ax_mean_roc.legend(
    loc="lower right", frameon=True, facecolor="white", edgecolor="lightgray"
)

ax_hp.legend(loc="best", frameon=True)
ax_hp.spines["top"].set_visible(False)
ax_hp.spines["right"].set_visible(False)
fig_hp.tight_layout()
fig_hp.savefig("svm_hyperplane_2d.png", dpi=300)

plt.show()