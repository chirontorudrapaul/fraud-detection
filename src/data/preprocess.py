from sklearn.preprocessing import StandardScaler

def preprocess_data(df, config):
    df = df.drop(columns=config["drop_columns"], errors="ignore")

    scaler = StandardScaler()
    df[config["scale_columns"]] = scaler.fit_transform(df[config["scale_columns"]])

    return df