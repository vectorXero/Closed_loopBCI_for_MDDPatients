import sklearn
from sklearn import svm
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
import numpy as np
from sklearn.preprocessing import StandardScaler
import Features
from Features import FeatureExtraction

model= SVC(kernel= "rbf", )
raw= "C:/Users/devsi/Downloads/sub-87957837_ses-1_task-restEC_eeg.bdf"
clf_rbf= make_pipeline(StandardScaler(), model)

features= FeatureExtraction.getFeatures(raw)


print(features)
