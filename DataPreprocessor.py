import pandas as pd


class DataPreprocessor:
    removed_columns: list[str] = []
    encoded_columns: list[str] = []
    used_normalization: str

    def __init__(self, data: pd.DataFrame):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Data must be pandas.DataFrame")
        self.data = data

    def remove_missing(self, threshold: float = 0.5):
        if not isinstance(threshold, float):
            raise TypeError("Threshold must be float")
        columns = self.data.columns[
            self.data.isna().sum(axis=0) / self.data.shape[0] < threshold
        ].tolist()

        self.removed_columns = self.data.columns[
            self.data.isna().sum(axis=0) / self.data.shape[0] >= threshold
        ].tolist()

        data = self.data[columns]
        for column in data.columns:
            data[column] = data[column].fillna(data[column].mode().iloc[0])
        self.data = data

    def encode_categorical(self):
        types = self.data.dtypes
        columns = types[(types == "object") | (types == "categorical")].index.to_list()
        for column in columns:
            categories = set()
            for index, value in enumerate(self.data[column]):
                value = value.replace(" ", "_")
                if value not in categories:
                    categories.add(value)
                    self.encoded_columns.append(column + "_" + value)
                    self.data[column + "_" + value] = 0
                self.data.loc[index, column + "_" + value] = 1

        self.data = self.data.drop(columns=columns)

    def normalize_numerical(self, method: str = "minmax"):
        if method not in ["minmax", "std"]:
            raise TypeError("Method must be one of ['minmax', 'std']")
        self.used_normalization = method
        types = self.data.dtypes
        columns = types[(types == "int64") | (types == "float64")].index.to_list()
        data = self.data
        match method:
            case "minmax":

                for column in columns:
                    deviation = data[column].max() - data[column].min()
                    if deviation == 0:
                        data[column] = 1.0
                        continue
                    data[column] = (data[column] - data[column].min()) / deviation
            case "std":
                for column in columns:
                    std = data[column].std()
                    if std == 0:
                        data[column] = 0.0
                        continue
                    data[column] = (data[column] - data[column].mean()) / std

        self.data = data

    def fit_transfrom(
        self, threshold: float = 0.5, method: str = "minmax"
    ) -> pd.DataFrame:
        self.remove_missing(threshold)
        self.encode_categorical()
        self.normalize_numerical(method)
        return self.data
