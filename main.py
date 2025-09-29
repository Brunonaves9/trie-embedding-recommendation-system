from collections import defaultdict

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


from src.embedding import Embedding
from src.trie import Trie
from src.preprocessing_data import PreprocessingData
from src.recommendation_system import RecommendationSystem


def recommend(query_genres, tfidf_matrix, title_to_index, top_k=10):
    candidate_title = trie.search(query_genres)
    if not candidate_title:
        return []
    candidate_indexes = []
    for title in candidate_title:
        if title in title_to_index:
            candidate_indexes.extend(title_to_index[title])

    if not(candidate_indexes):
        return []

    candidate_tfidf = tfidf_matrix[candidate_indexes]
    similarity = cosine_similarity(candidate_tfidf, candidate_tfidf)

    np.fill_diagonal(similarity, 0)
    avg_sim_scores = np.mean(similarity, axis=1)
    top_indices = np.argsort(avg_sim_scores)[::-1][:top_k]

    recommendations = [df.iloc[candidate_indexes[i]]['title'] for i in top_indices]
    return recommendations


if __name__ == '__main__':
    # Loading and preprocessing data
    path_data = 'data/tmdb_5000_movies.csv'
    preprocessor = PreprocessingData()
    df = preprocessor.import_data(path_data)

    # Generating TF-IDF embeddings
    embedder = Embedding()
    tfidf_matrix, title_to_index = embedder.embedding_tfidf(df)

    # Generating Trie structure
    trie = Trie()
    for _, row in df.iterrows():
        title = row['title']
        genres = row['genres']
        trie.insert(genres, title)

    # Example usage
    title_to_index = defaultdict(list)
    for idx, title in enumerate(df['title']):
        title_to_index[title].append(idx)

    query_genres = ['Drama', 'Romance']
    recommendations = recommend(query_genres, tfidf_matrix, title_to_index, top_k=10)
    print("Recommendations for genres {}: \n{}".format(query_genres, recommendations))