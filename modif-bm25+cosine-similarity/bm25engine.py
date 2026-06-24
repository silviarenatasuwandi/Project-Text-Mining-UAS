# =========================================================================
# SISTEM TEMU-KEMBALI INFORMASI BERITA ENERGI INDONESIA
# METODE:
# 1. OKAPI BM25
# 2. COSINE SIMILARITY (TF-IDF)
# =========================================================================

import pandas as pd
import re
import math
import numpy as np

from collections import Counter

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Cosine Similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================================
# DOWNLOAD STOPWORDS
# =========================================================================
try:
    nltk.data.find('corpora/stopwords')

except LookupError:
    nltk.download('stopwords')


# =========================================================================
# BM25 ENGINE
# =========================================================================
class BM25Engine:

    # =========================================================================
    # CONSTRUCTOR
    # =========================================================================
    def __init__(self, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.stop_words = set(
            stopwords.words('english')
        )

        self.stemmer = PorterStemmer()

    # =========================================================================
    # LOAD DATASET
    # =========================================================================
    def load_data(self, path):

        df = pd.read_csv(path)

        # Hilangkan nilai kosong
        df = df.fillna('')

        # Gabungkan beberapa kolom menjadi satu dokumen
        df['text'] = (
            df['title'].astype(str) + " " +
            df['body'].astype(str) + " " +
            df['tags'].astype(str)
        )

        self.df = df

        # Bangun corpus
        self.documents = self.build_corpus(df)

        # Training BM25
        self._fit(self.documents)

        # TF-IDF
        self.tfidf = TfidfVectorizer(
            tokenizer=self.tokenize,
            lowercase=False,
            token_pattern=None
        )

        self.tfidf_matrix = self.tfidf.fit_transform(
            df['text']
        )

        return df

    # =========================================================================
    # BUILD CORPUS
    # =========================================================================
    def build_corpus(self, df):

        corpus = []

        for _, row in df.iterrows():

            tokens = self.tokenize(
                row['text']
            )

            corpus.append(tokens)

        return corpus

    # =========================================================================
    # PREPROCESSING
    # CASE FOLDING
    # TOKENIZING
    # STOPWORD REMOVAL
    # STEMMING
    # =========================================================================
    def tokenize(self, text):

        words = re.findall(
            r'\w+',
            str(text).lower()
        )

        words = [

            word

            for word in words

            if word not in self.stop_words

        ]

        words = [

            self.stemmer.stem(word)

            for word in words

        ]

        return words
            # =========================================================================
    # TRAINING BM25
    # MENGHITUNG TF, DF, DAN IDF
    # =========================================================================
    def _fit(self, corpus):

        # Jumlah dokumen
        self.corpus_size = len(corpus)

        # Panjang setiap dokumen
        self.doc_len = [

            len(doc)

            for doc in corpus

        ]

        # Rata-rata panjang dokumen
        self.avg_doc_len = (

            sum(self.doc_len) / self.corpus_size

            if self.corpus_size > 0

            else 1

        )

        # Menyimpan TF, DF, dan IDF
        self.tf = []

        self.df_counts = {}

        self.idf = {}

        # =====================================================
        # HITUNG TERM FREQUENCY DAN DOCUMENT FREQUENCY
        # =====================================================
        for doc in corpus:

            frequencies = Counter(doc)

            self.tf.append(
                frequencies
            )

            for word in frequencies:

                self.df_counts[word] = (

                    self.df_counts.get(word, 0)

                    + 1

                )

        # =====================================================
        # HITUNG IDF BM25
        # =====================================================
        for term, freq in self.df_counts.items():

            self.idf[term] = math.log(

                1 +

                (

                    self.corpus_size - freq + 0.5

                )

                /

                (

                    freq + 0.5

                )

            )

    # =========================================================================
    # BM25 SCORE
    # =========================================================================
    def score(self, query_tokens, index):

        score = 0.0

        doc = self.tf[index]

        doc_len = self.doc_len[index]

        for term in query_tokens:

            if term not in doc:
                continue

            freq = doc[term]

            idf = self.idf.get(
                term,
                0
            )

            numerator = (

                idf *

                freq *

                (self.k1 + 1)

            )

            denominator = (

                freq +

                self.k1 *

                (

                    1 - self.b +

                    self.b *

                    doc_len /

                    self.avg_doc_len

                )

            )

            score += (

                numerator /

                denominator

            )

        return score
            # =========================================================================
    # HIGHLIGHT QUERY
    # =========================================================================
    def highlight_text(self, text, query):

        highlighted = str(text)

        for word in query.split():

            pattern = re.compile(
                re.escape(word),
                re.IGNORECASE
            )

            highlighted = pattern.sub(
                lambda match:
                "<b>" + match.group(0) + "</b>",
                highlighted
            )

        return highlighted


    # =========================================================================
    # GENERATE SNIPPET
    # MENAMPILKAN POTONGAN TEKS YANG MENGANDUNG QUERY
    # =========================================================================
    def generate_snippet(
        self,
        text,
        query,
        window=250
    ):

        text = str(text)

        lower_text = text.lower()

        query_words = query.lower().split()

        for word in query_words:

            position = lower_text.find(word)

            if position != -1:

                start = max(
                    0,
                    position - window // 2
                )

                end = min(
                    len(text),
                    position + window // 2
                )

                snippet = text[start:end]

                return self.highlight_text(
                    snippet,
                    query
                )

        return self.highlight_text(
            text[:window],
            query
        )


    # =========================================================================
    # MEMBUAT SNIPPET UNTUK HASIL PENCARIAN
    # =========================================================================
    def add_snippet(
        self,
        results_df,
        query
    ):

        if len(results_df) == 0:
            return results_df

        results_df = results_df.copy()

        results_df['snippet'] = (

            results_df['body']

            .astype(str)

            .apply(

                lambda text:

                self.generate_snippet(
                    text,
                    query
                )

            )

        )

        return results_df
            # =========================================================================
    # SEARCH BM25
    # =========================================================================
    def search_bm25(
        self,
        query,
        top_k=10
    ):

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return pd.DataFrame()

        bm25_scores = np.array([

            self.score(
                query_tokens,
                i
            )

            for i in range(
                self.corpus_size
            )

        ])

        valid_indices = np.where(
            bm25_scores > 0
        )[0]

        if len(valid_indices) == 0:
            return pd.DataFrame()

        sorted_indices = valid_indices[

            np.argsort(
                bm25_scores[valid_indices]
            )[::-1]

        ]

        top_indices = sorted_indices[:top_k]

        results_df = self.df.iloc[
            top_indices
        ].copy()

        results_df['score'] = (
            bm25_scores[top_indices]
        )

        results_df = self.add_snippet(
            results_df,
            query
        )

        return results_df


    # =========================================================================
    # SEARCH COSINE SIMILARITY
    # =========================================================================
    def search_cosine(
        self,
        query,
        top_k=10
    ):

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return pd.DataFrame()

        query_vector = self.tfidf.transform(
            [query]
        )

        cosine_scores = cosine_similarity(

            query_vector,

            self.tfidf_matrix

        ).flatten()

        valid_indices = np.where(
            cosine_scores > 0
        )[0]

        if len(valid_indices) == 0:
            return pd.DataFrame()

        sorted_indices = valid_indices[

            np.argsort(
                cosine_scores[valid_indices]
            )[::-1]

        ]

        top_indices = sorted_indices[:top_k]

        results_df = self.df.iloc[
            top_indices
        ].copy()

        results_df['score'] = (
            cosine_scores[top_indices]
        )

        results_df = self.add_snippet(
            results_df,
            query
        )

        return results_df
            # =========================================================================
    # EVALUASI PRECISION DAN RECALL OTOMATIS
    # =========================================================================
    def evaluate_search(
        self,
        results_df,
        query
    ):

        query_tokens = self.tokenize(query)

        if (
            len(results_df) == 0
            or
            len(query_tokens) == 0
        ):

            return {
                "precision": 0.0,
                "recall": 0.0,
                "retrieved": 0,
                "relevant": 0,
                "relevant_retrieved": 0
            }

        # =====================================================
        # TOTAL DOKUMEN YANG DIAMBIL SISTEM
        # =====================================================
        total_retrieved = len(
            results_df
        )

        # =====================================================
        # HITUNG RELEVANT RETRIEVED
        # =====================================================
        relevant_retrieved = 0

        for _, row in results_df.iterrows():

            doc_tokens = self.tokenize(
                row['text']
            )

            if any(

                token in doc_tokens

                for token in query_tokens

            ):

                relevant_retrieved += 1

        # =====================================================
        # HITUNG TOTAL RELEVANT DI DATASET
        # =====================================================
        total_relevant = 0

        for doc_tokens in self.documents:

            if any(

                token in doc_tokens

                for token in query_tokens

            ):

                total_relevant += 1

        # =====================================================
        # PRECISION
        # =====================================================
        precision = (

            relevant_retrieved /

            total_retrieved

        ) * 100

        # =====================================================
        # RECALL
        # =====================================================
        if total_relevant > 0:

            recall = (

                relevant_retrieved /

                total_relevant

            ) * 100

        else:

            recall = 0

        return {

            "precision": round(
                precision,
                2
            ),

            "recall": round(
                recall,
                2
            ),

            "retrieved": total_retrieved,

            "relevant": total_relevant,

            "relevant_retrieved": relevant_retrieved
        }