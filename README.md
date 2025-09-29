> # Film Filtering and Recommendation System Using Trie Tree and TF-IDF
---
This project aims to implement a film filtering and recommendation system using a Trie tree and TF-IDF. 
The Trie tree, proposed by De La Briandais (1959) and formally named by Fredkin (1960), 
is a tree-like data structure used for efficient sequence identification. In this project, 
the Trie is used to hierarchically organize films by genre, enabling rapid initial filtering.

Semantic analysis is performed using the TF-IDF (Term Frequency-Inverse Document Frequency) 
technique from the scikit-learn library. This technique transforms texts into weighted numerical vectors, 
allowing for the measurement of similarity between films through cosine similarity.