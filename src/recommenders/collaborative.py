import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import implicit
import pandas as pd
import numpy as np
from psycopg2.extras import execute_values
from scipy.sparse import csr_matrix

from src.core.database import get_connection

# IMPORT CONFIGURATIONS
from src.core.recommender_config import (
    WEIGHT_VIEW,
    WEIGHT_ORDER,
    WEIGHT_QUANTITY,
    HYBRID_CONTENT_WEIGHT,
    HYBRID_COLLABORATIVE_WEIGHT,
    ALS_FACTORS,
    ALS_ITERATIONS,
    ALS_REGULARIZATION,
    MIN_SCORE_THRESHOLD,
    SIMILARITY_MIN_LIMIT,
)

def train_collaborative_filtering(top_k=20):
    """
    Core engine for the Collaborative Filtering (CF) Recommendation System.

    Workflow:
    1. Extracts raw interaction metrics (views, orders, quantity) from DB.
    2. Calculates interaction_score on-the-fly using Pandas vectorization.
    3. Maps UUIDs to integers (required by machine learning math).
    4. Builds a compressed Sparse Matrix (CSR).
    5. Trains the Alternating Least Squares (ALS) model to find hidden patterns.
    6. Extracts item-item similarities and upserts collaborative_score to the DB.
    """
    print("Initializing Collaborative Filtering (ALS) training...")
    conn = get_connection()

    try:
        # ==========================================
        # DATA EXTRACTION
        # ==========================================
        # We fetch raw facts instead of pre-calculated scores for maximum flexibility.
        query = """
            SELECT session_id, product_id, view_count, order_count, total_quantity 
            FROM session_product_interactions;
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

        # ==========================================
        # INTERACTION SCORE CALCULATION
        # ==========================================
        print(
            f"Calculating interaction_score using Weights: V={WEIGHT_VIEW}, O={WEIGHT_ORDER}, Q={WEIGHT_QUANTITY}..."
        )
        # We apply the weights from config file
        df["interaction_score"] = (
            df["view_count"].astype(float) * WEIGHT_VIEW
            + df["order_count"].astype(float) * WEIGHT_ORDER
            + df["total_quantity"].astype(float) * WEIGHT_QUANTITY
        )

        # Ensure scores are normalized between 0 and 1.0 (Scipy requirement)
        df["interaction_score"] = np.clip(df["interaction_score"], 0, 1.0)

        # Filter out very weak signals to keep the matrix clean
        df = df[df["interaction_score"] > MIN_SCORE_THRESHOLD]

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
        print(
            f"Training ALS model (Factors: {ALS_FACTORS}, Iterations: {ALS_ITERATIONS})..."
        )

        # Initialize the model using hyperparameters from config.
        # factors: Number of latent features (hidden patterns to discover).
        # iterations: How many times it alternates between User and Item matrices.
        model = implicit.als.AlternatingLeastSquares(
            factors=ALS_FACTORS,
            regularization=ALS_REGULARIZATION,
            iterations=ALS_ITERATIONS,
            random_state=42,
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
                if final_score >= SIMILARITY_MIN_LIMIT:
                    # Provide default values to prevent Not-Null errors on first-time pairs
                    default_content_score = 0.0
                    # Initial similarity calculation using weights from config
                    initial_similarity = HYBRID_COLLABORATIVE_WEIGHT * final_score

                    records_to_update.append(
                        (
                            current_product_uuid,  # product_a_id
                            recommended_product_uuid,  # product_b_id
                            final_score,  # collaborative_score
                            default_content_score,  # content_score
                            initial_similarity,  # similarity_score
                        )
                    )

        if records_to_update:
            print(f"Updating DB with {len(records_to_update)} collaborative scores...")

            # Note:
            # We ONLY update the collaborative_score here, we don't overwrite the content_score.
            # We also calculate the hybrid similarity_score on the fly using config weights.
            update_query = f"""
                INSERT INTO product_similarities 
                    (product_a_id, product_b_id, collaborative_score, content_score, similarity_score)
                VALUES %s
                ON CONFLICT (product_a_id, product_b_id) DO UPDATE
                SET 
                    collaborative_score = EXCLUDED.collaborative_score,
                    -- Hybrid Score Logic using config weights
                    similarity_score = ({HYBRID_CONTENT_WEIGHT} * product_similarities.content_score) + 
                                       ({HYBRID_COLLABORATIVE_WEIGHT} * EXCLUDED.collaborative_score),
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
