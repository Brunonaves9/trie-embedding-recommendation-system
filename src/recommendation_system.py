from collections import defaultdict

from keras.src.losses import cosine_similarity
import numpy as np

class RecommendationSystem:
    def __init__(self, tfidf_matrix, title_to_index, df):
        self.tfidf_matrix = tfidf_matrix
        self.title_to_index = title_to_index
        self.df = df
        self.title_to_index = self.title_mapping()

    def title_mapping(self):
        title_to_index = defaultdict(list)
        for index, title in enumerate(self.df['title']):
            title_to_index[title].append(index)
        return title_to_index

    def recommend(self, query_genres, top_k=10):

        candidate_titles = self.model.trie.search(query_genres)
        if not candidate_titles:
            return []

        candidate_indexes = []
        for title in candidate_titles:
            if title in self.title_to_index:
                candidate_indexes.extend(self.title_to_index[title])

        if not candidate_indexes:
            return []

        candidate_tfidf = self.model.tfidf_matrix[candidate_indexes]
        similarity = cosine_similarity(candidate_tfidf, candidate_tfidf)

        avg_sim_scores = np.mean(similarity, axis=1)
        top_indices = np.argsort(avg_sim_scores)[::-1][:top_k]

        recommendations = [self.df.iloc[candidate_indexes[i]]['title'] for i in top_indices]
        return recommendations