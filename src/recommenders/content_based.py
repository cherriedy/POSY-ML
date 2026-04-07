import pandas as pd
from psycopg2.extras import execute_values
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.core.database import get_connection


def train_content_based(top_k=20):
    """
    Core engine for the Content-Based Recommendation System.

    Workflow:
    1. Extracts product data and categorical attributes (Cuisine, Taste, Dietary) from PostgreSQL.
    2. Applies Feature Engineering (Weighting) to prioritize strict culinary boundaries.
    3. Computes the TF-IDF matrix and Cosine Similarity to find product relationships.
    4. Upserts the Top-K most similar items for each product into the database.
    """
    print("Initializing content-based recommendation training...")
    conn = get_connection()

    try:
        # ==========================================
        # DATA EXTRACTION & PREPROCESSING
        # ==========================================
        # We use LEFT JOINs to guarantee retrieval of all products, even those lacking specific attributes.
        # COALESCE is critical here: it prevents 'NULL' values from breaking the string concatenation later.
        # PostgreSQL's array_to_string() flattens Enum arrays (e.g., {SPICY, SWEET} -> "SPICY SWEET")
        # directly at the database level, significantly reducing Pandas processing overhead.
        query = """
            SELECT 
                p.id, 
                p.name,
                COALESCE(c.name, '') AS cuisine_name,
                COALESCE(pa.meal_session::text, '') AS meal_session,
                COALESCE(array_to_string(pa.taste_profile::text[], ' '), '') AS taste_profile,
                COALESCE(array_to_string(pa.dietary_tags::text[], ' '), '') AS dietary_tags,
                COALESCE(pa.spice_level::text, '') AS spice_level,
                COALESCE(pa.season::text, '') AS season
            FROM products p
            LEFT JOIN product_attributes pa ON p.id = pa.product_id
            LEFT JOIN cuisines c ON pa.cuisine_id = c.id;
        """
        df = pd.read_sql(query, conn)

        if df.empty:
            print("⚠️ No products found in the database. Aborting training.")
            return

        # Double-check and sanitize any remaining nulls from the dataframe
        df.fillna("", inplace=True)

        # ==========================================
        # FEATURE ENGINEERING & WEIGHTING
        # ==========================================
        print("Applying domain-specific feature weighting...")

        # Not all features are equal. We artificially multiply critical tags so TF-IDF
        # assigns them a massive Term Frequency (TF) score. This ensures that when the
        # system analyzes a session's history to match products, it strictly respects
        # these core culinary boundaries rather than just matching generic meal times.

        # 1. Hard Constraints (x4): A Vegan must NEVER be recommended meat.
        weight_dietary = (df["dietary_tags"] + " ") * 4

        # 2. Core Preferences (x2): Cuisines and Tastes strongly define user satisfaction.
        weight_cuisine = (df["cuisine_name"] + " ") * 2
        weight_taste = (df["taste_profile"] + " ") * 2

        # Note: We prepend "spice_" to spice_level (e.g., "spice_3") to explicitly treat
        # it as a categorical string token rather than a meaningless integer.
        df["combined_features"] = (
            df["name"]
            + " "
            + weight_cuisine
            + df["meal_session"]
            + " "
            + weight_taste
            + weight_dietary
            + df["season"]
            + " "
            + "spice_"
            + df["spice_level"].astype(str)
        )

        # ==========================================
        # TF-IDF VECTORIZATION & SIMILARITY
        # ==========================================
        print("Computing TF-IDF matrices and Cosine Similarities...")

        # Convert the weighted text documents into a sparse matrix of TF-IDF features.
        tfidf = TfidfVectorizer()
        tfidf_matrix = tfidf.fit_transform(df["combined_features"])

        # Calculate the dot product of the matrix against itself to find the angle (similarity)
        # between all product vectors. Result is an N x N matrix (Values: 0.0 to 1.0).
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

        # ==========================================
        # FILTER TOP-K RECOMMENDATIONS
        # ==========================================
        print(f"Extracting the Top {top_k} similar matches per product...")
        records_to_insert = []
        product_ids = df["id"].tolist()

        for idx, row in df.iterrows():
            current_product_id = row["id"]

            # Retrieve similarity scores for the current product against all others
            similarity_scores = list(enumerate(cosine_sim[idx]))

            # Sort by score in descending order. We slice [1 : top_k + 1] to bypass
            # index 0, which is always the product comparing against itself (score = 1.0).
            similarity_scores = sorted(
                similarity_scores, key=lambda x: x[1], reverse=True
            )
            top_similar = similarity_scores[1 : top_k + 1]

            for i, score in top_similar:
                recommended_product_id = product_ids[i]
                final_score = float(score)

                # Filter out weak correlations to keep the database lightweight and relevant
                if final_score >= 0.1:
                    # Tuple structure matches the SQL INSERT statement below.
                    # Note: collaborative_score is initialized to 0; it will be populated
                    # later by a separate Collaborative Filtering worker.
                    records_to_insert.append(
                        (
                            current_product_id,  # product_a_id
                            recommended_product_id,  # product_b_id
                            final_score,  # similarity_score
                            final_score,  # content_score
                            0,  # collaborative_score
                        )
                    )

        # ==========================================
        # BULK DATABASE UPSERT
        # ==========================================
        if records_to_insert:
            print(f"Upserting {len(records_to_insert)} recommendation pairs to DB...")

            # Using execute_values for high-performance bulk insertions.
            # The 'ON CONFLICT' clause safely handles existing pairs by updating their scores.
            insert_query = """
                INSERT INTO product_similarities 
                    (product_a_id, product_b_id, similarity_score, content_score, collaborative_score)
                VALUES %s
                ON CONFLICT (product_a_id, product_b_id) DO UPDATE
                SET 
                    similarity_score = EXCLUDED.similarity_score,
                    content_score = EXCLUDED.content_score,
                    collaborative_score = EXCLUDED.collaborative_score,
                    updated_at = NOW();
            """

            with conn.cursor() as cur:
                execute_values(cur, insert_query, records_to_insert)
                conn.commit()

            print("Content-based training successfully completed.")
        else:
            print("No suitable similarities found above the 0.1 threshold.")

    except Exception as e:
        print(f"Critical error during training: {e}")
        if conn:
            conn.rollback()  # Ensure no partial transactions lock the DB
    finally:
        if conn:
            conn.close()


# if __name__ == "__main__":
#     train_content_based()
