import pandas as pd
import ast

class PreprocessingData:
    def __init__(self):
        pass

    def import_data(self, filepath):
        df = pd.read_csv(filepath)
        df = df[['title', 'genres', 'overview']].dropna()
        df['genres'] = df['genres'].apply(self.parse_genres)
        return df

    def parse_genres(self, genres_str):
        try:
            genres_list = ast.literal_eval(genres_str)
            return [genre['name'] for genre in genres_list]
        except (ValueError, SyntaxError):
            return []