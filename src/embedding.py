from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

class Embedding:

    def __init__(self):
        pass

    def embedding_tfidf(self, df):
        tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_matrix = tfidf.fit_transform(df['overview'])
        title_to_index = pd.Series(df.index, index=df['title'])

        return tfidf_matrix, title_to_index