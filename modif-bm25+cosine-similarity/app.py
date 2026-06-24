from flask import Flask, render_template, request
from bm25engine import BM25Engine

app = Flask(__name__)

# ============================================================
# INISIALISASI SEARCH ENGINE
# ============================================================
search_engine = BM25Engine()

search_engine.load_data(
    'Sectors_App_Energy_News.csv'
)

# ============================================================
# HALAMAN UTAMA
# ============================================================
@app.route('/', methods=['GET', 'POST'])
def index():

    query = ""

    top_k = 10

    bm25_results = []
    cosine_results = []

    bm25_evaluation = None
    cosine_evaluation = None

    if request.method == 'POST':

        query = request.form.get(
            'query',
            ''
        ).strip()

        try:

            top_k = int(
                request.form.get(
                    'top_k',
                    10
                )
            )

        except ValueError:

            top_k = 10

        if query:

            # ====================================================
            # BM25
            # ====================================================
            bm25_df = search_engine.search_bm25(
                query,
                top_k
            )

            bm25_results = (
                bm25_df.to_dict(
                    orient='records'
                )
                if not bm25_df.empty
                else []
            )

            bm25_evaluation = (
                search_engine.evaluate_search(
                    bm25_df,
                    query
                )
                if not bm25_df.empty
                else None
            )

            # ====================================================
            # COSINE SIMILARITY
            # ====================================================
            cosine_df = search_engine.search_cosine(
                query,
                top_k
            )

            cosine_results = (
                cosine_df.to_dict(
                    orient='records'
                )
                if not cosine_df.empty
                else []
            )

            cosine_evaluation = (
                search_engine.evaluate_search(
                    cosine_df,
                    query
                )
                if not cosine_df.empty
                else None
            )

    return render_template(

        'index.html',

        query=query,

        top_k=top_k,

        bm25_results=bm25_results,

        cosine_results=cosine_results,

        bm25_evaluation=bm25_evaluation,

        cosine_evaluation=cosine_evaluation
    )


# ============================================================
# RUN APP
# ============================================================
if __name__ == '__main__':

    app.run(
        debug=True
    )