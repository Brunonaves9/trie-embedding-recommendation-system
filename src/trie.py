from src.trie_node import TrieNode

class Trie():
    def __init__(self):
        self.root = TrieNode()

    def insert(self, path, movie_title):
        node = self.root
        for key in path:
            if key not in node.children:
                node.children[key] = TrieNode()
            node = node.children[key]
        node.movies.append(movie_title)

    def search(self, path):
        node = self.root
        for key in path:
            if key not in node.children:
                return []
            node = node.children[key]
        return self._collect_movies(node)

    def _collect_movies(self, node=None):
        if node is None:
            node = self.root
        movies = list(node.movies)
        for child in node.children.values():
            movies.extend(self._collect_movies(child))
        return movies