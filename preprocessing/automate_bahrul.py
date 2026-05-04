import pandas as pd
from sklearn.preprocessing import StandardScaler


def preprocess_data(input_path, output_path):
    
    df = pd.read_csv(input_path)

    df_clean = df.copy()

    df_clean = df_clean.drop_duplicates()

    Q1 = df_clean.quantile(0.25)
    Q3 = df_clean.quantile(0.75)
    IQR = Q3 - Q1

    outliers = ((df_clean < (Q1 - 1.5 * IQR)) | 
                (df_clean > (Q3 + 1.5 * IQR))).sum()

    print("Outlier count per column:\n", outliers)

    scaler = StandardScaler()

    num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    df_clean[num_cols] = scaler.fit_transform(df_clean[num_cols])

    df_clean.to_csv(output_path, index=False)

    print(f"\nPreprocessing selesai. Data disimpan di: {output_path}")


if __name__ == "__main__":
    preprocess_data(
        input_path="heart_raw/heart.csv",
        output_path="preprocessing/heart_preprocessing/heart_clean.csv"
    )