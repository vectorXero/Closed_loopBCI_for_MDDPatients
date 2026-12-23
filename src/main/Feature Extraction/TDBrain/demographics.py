from pathlib import Path
import numpy as np
import pandas as pd

##GENERATED WITH GEMINI
class DemographicExtraction:
    CSV_PATH = r'C:\Users\devsi\Downloads\TDBRAIN_participants_V3.1 - TDBRAIN-V3.1.csv'
    ID_COL = 'TDBRAIN_ID'
    AGE_COL = 'age'
    GENDER_COL = 'gender'

    _demo_df = None

    @classmethod
    def _load_df(cls):
        if cls._demo_df is None:
            df = pd.read_csv(cls.CSV_PATH)
            # 1. Drop blank rows where TDBRAIN_ID is NaN
            df = df.dropna(subset=[cls.ID_COL]).copy()
            # 2. Convert to clean string (removes trailing '.0' if read as float)
            clean_ids = df[cls.ID_COL].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
            df[cls.ID_COL] = [x if x.startswith('sub-') else f'sub-{x}' for x in clean_ids]
            cls._demo_df = df.drop_duplicates(subset=[cls.ID_COL]).set_index(cls.ID_COL)
        return cls._demo_df

    @classmethod
    def getDemographics(cls, fileName):
        df = cls._load_df()
        sub_id = Path(fileName).parts[-4]  # Extracts 'sub-87957837'

        age = float(df.loc[sub_id, cls.AGE_COL])
        gender_raw = str(df.loc[sub_id, cls.GENDER_COL]).strip().upper()
        gender = 1.0 if gender_raw in ['M', 'MALE', '1', '1.0'] else 0.0

        return np.array([age, gender], dtype=float)
