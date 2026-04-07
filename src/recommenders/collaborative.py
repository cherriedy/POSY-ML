import os
# Fix cảnh báo OpenBLAS threadpool của thư viện implicit
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import implicit
import pandas as pd
from psycopg2.extras import execute_values
from scipy.sparse import csr_matrix

from src.core.database import get_connection


def train_collaborative_filtering(top_k=20):
    """
    Core engine for the Collaborative Filtering (CF) Recommendation System.

    Workflow:
    1. Extracts implicit feedback (interaction_score) from Table Sessions.
    2. Maps UUIDs to integers (required by machine learning math).
    3. Builds a compressed Sparse Matrix (CSR).
    4. Trains the Alternating Least Squares (ALS) model to find hidden patterns.
    5. Extracts item-item similarities and upserts collaborative_score to the DB.
    """
    print("Initializing Collaborative Filtering (ALS) training...")
    conn = get_connection()

    try:
        # ==========================================
        # DATA EXTRACTION
        # ==========================================
        # We only need sessions, products, and their interaction scores.
        query = """
            SELECT session_id, product_id, interaction_score 
            FROM session_product_interactions
            WHERE interaction_score > 0;
        """

        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
            col_names = [desc[0] for desc in cur.description]

        df = pd.DataFrame(rows, columns=col_names)

        if df.empty or len(df) < 10:
            print(
                "Not enough interaction data yet to train CF model. Need more sessions!"
            )
            return

        # Ensure scores are floats for Scipy
        df["interaction_score"] = df["interaction_score"].astype(float)

        # ==========================================
        # UUID TO INTEGER MAPPING
        # ==========================================
        print("Mapping UUIDs to Integer indices...")
        # Machine learning models (like implicit) CANNOT read string UUIDs.
        # They need sequential integers (0, 1, 2, 3...) for matrix rows and columns.

        # Convert to categorical and extract integer codes
        df["session_idx"] = df["session_id"].astype("category")
        df["product_idx"] = df["product_id"].astype("category")

        session_codes = df["session_idx"].cat.codes
        product_codes = df["product_idx"].cat.codes

        # Save the dictionary to map integer back to UUID later
        # Example: {0: 'uuid-1', 1: 'uuid-2'}
        idx_to_product_uuid = dict(enumerate(df["product_idx"].cat.categories))

        num_sessions = len(df["session_idx"].cat.categories)
        num_products = len(df["product_idx"].cat.categories)

        # ==========================================
        # BUILD SPARSE MATRIX (CSR)
        # ==========================================
        print(
            f"Building Sparse Matrix: {num_sessions} Sessions x {num_products} Products"
        )

        # Create a Compressed Sparse Row (CSR) matrix.
        # Format: csr_matrix((data, (row_ind, col_ind)), [shape=(M, N)])
        # implicit library expects a User-Item matrix for training.
        user_item_matrix = csr_matrix(
            (
                df["interaction_score"].values,
                (session_codes.values, product_codes.values),
            ),
            shape=(num_sessions, num_products),
        )

        # ==========================================
        # TRAIN ALS MODEL
        # ==========================================
        print("Training Alternating Least Squares (ALS) model...")

        # Initialize the model.
        # factors: Number of latent features (hidden patterns to discover).
        # iterations: How many times it alternates between User and Item matrices.
        model = implicit.als.AlternatingLeastSquares(
            factors=50, regularization=0.1, iterations=20, random_state=42
        )

        # Fit the model using the user-item matrix
        model.fit(user_item_matrix)

        # ==========================================
        # EXTRACT SIMILARITIES & UPSERT DB
        # ==========================================
        print(f"Extracting Top {top_k} similar items for Cross-Selling...")
        records_to_update = []

        # We loop through every unique product index we have
        for product_idx in range(num_products):
            current_product_uuid = idx_to_product_uuid[product_idx]

            # The model calculates cosine similarity of the item's latent factors
            # Returns a tuple: (array_of_item_indices, array_of_scores)
            similar_items, scores = model.similar_items(product_idx, N=top_k + 1)

            for i, score in zip(similar_items, scores):
                # Skip itself (it's always index 0 with score ~1.0)
                if i == product_idx:
                    continue

                recommended_product_uuid = idx_to_product_uuid[i]
                final_score = float(score)

                # Only save meaningful correlations
                if final_score >= 0.1:
                    # Cung cấp giá trị mặc định để tránh lỗi Not-Null khi INSERT cặp món ăn mới
                    default_content_score = 0.0
                    default_similarity_score = 0.6 * final_score

                    records_to_update.append(
                        (
                            current_product_uuid,      # product_a_id
                            recommended_product_uuid,  # product_b_id
                            final_score,               # collaborative_score
                            default_content_score,     # content_score
                            default_similarity_score   # similarity_score
                        )
                    )

        if records_to_update:
            print(f"Updating DB with {len(records_to_update)} collaborative scores...")

            # Note: We ONLY update the collaborative_score here.
            # We don't overwrite the content_score.
            # We also calculate the hybrid similarity_score on the fly!
            update_query = """
                INSERT INTO product_similarities 
                    (product_a_id, product_b_id, collaborative_score, content_score, similarity_score)
                VALUES %s
                ON CONFLICT (product_a_id, product_b_id) DO UPDATE
                SET 
                    collaborative_score = EXCLUDED.collaborative_score,
                        -- Hybrid Score Logic: 40%% Content + 60%% Collaborative
                    similarity_score = (0.4 * product_similarities.content_score) + (0.6 * EXCLUDED.collaborative_score),
                    updated_at = NOW();
            """

            with conn.cursor() as cur:
                execute_values(cur, update_query, records_to_update)
                conn.commit()

            print("Collaborative Filtering training successfully completed.")
        else:
            print("No strong collaborative similarities found.")

    except Exception as e:
        print(f"Critical error during CF training: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()


# if __name__ == "__main__":
#     train_collaborative_filtering()