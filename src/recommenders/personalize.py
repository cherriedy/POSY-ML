from datetime import datetime, timedelta
from decimal import Decimal
from typing import List

import pandas as pd
from psycopg2.extras import execute_values

from src.core.database import get_connection


def generate_personalized_recommendation(
    session_id: str, basket_product_ids: List[str], top_k: int = 5
):
    """
    Basket-Level Real-Time Personalization Engine.
    Fetches recommendations based on the ENTIRE basket, utilizing score aggregation
    and excluding items already in the basket.
    """
    # Return an empty list if the basket is empty
    if not basket_product_ids:
        print(f"[Personalize] Session {session_id}: Empty basket, skipping.")
        return []

    print(
        f"[Personalize] Session {session_id}: Starting personalization for {len(basket_product_ids)} basket item(s)."
    )
    conn = get_connection()
    try:
        # Convert List to Tuple for safe SQL parameter binding (for IN / NOT IN operators)
        formatted_ids = tuple(basket_product_ids)

        # ==========================================
        # CANDIDATE GENERATION (AGGREGATION)
        # ==========================================
        # Use SUM() for similarity_score to accumulate points if a candidate
        # is recommended by multiple items currently in the basket.
        sim_query = """
            SELECT ps.product_b_id, 
                   SUM(ps.similarity_score) AS base_score, 
                   AVG(ps.collaborative_score) AS avg_collaborative_score, 
                   AVG(ps.content_score) AS avg_content_score,
                   COALESCE(array_to_string(pa.dietary_tags::text[], ' '), '') AS dietary_tags, 
                   COALESCE(c.name, '') as cuisine_name, 
                   COALESCE(array_to_string(pa.taste_profile::text[], ' '), '') AS taste_profile,
                   pa.spice_level
            FROM product_similarities ps
            JOIN products p ON ps.product_b_id = p.id
            LEFT JOIN product_attributes pa ON p.id = pa.product_id
            LEFT JOIN cuisines c ON pa.cuisine_id = c.id
            WHERE ps.product_a_id IN %s
              AND ps.product_b_id NOT IN %s
            GROUP BY ps.product_b_id, pa.dietary_tags, c.name, pa.taste_profile, pa.spice_level
            ORDER BY base_score DESC
            LIMIT 50;
        """

        with conn.cursor() as cur:
            # Pass formatted_ids twice: once for the IN clause (finding candidates)
            # and once for the NOT IN clause (excluding current basket items)
            cur.execute(sim_query, (formatted_ids, formatted_ids))
            rows = cur.fetchall()

            if not rows:
                print(
                    f"[Personalize] Session {session_id}: No similar products found in product_similarities."
                )
                return []

            col_names = [desc[0] for desc in cur.description]
            df_candidates = pd.DataFrame(rows, columns=col_names)

        print(
            f"[Personalize] Session {session_id}: {len(df_candidates)} candidate(s) generated."
        )

        # ==========================================
        # SESSION PROFILE FETCHING
        # ==========================================
        pref_query = f"""
            SELECT dietary_restrictions, favorite_cuisines, favorite_taste_profile, avg_spice_preference
            FROM session_preferences
            WHERE session_id = '{session_id}';
        """

        with conn.cursor() as cur:
            cur.execute(pref_query)
            pref_rows = cur.fetchall()

            if not pref_rows:
                print(
                    f"[Personalize] Session {session_id}: No session preferences found, returning top {top_k} by base_score."
                )
                df_result = df_candidates.head(top_k)[["product_b_id", "base_score"]]
                df_result = df_result.rename(
                    columns={"base_score": "final_hybrid_score"}
                )
                return df_result.to_dict("records")

            pref_cols = [desc[0] for desc in cur.description]
            df_pref = pd.DataFrame(pref_rows, columns=pref_cols)

        prefs = df_pref.iloc[0]
        print(
            f"[Personalize] Session {session_id}: Preferences loaded — "
            f"dietary_restrictions={list(prefs['dietary_restrictions'] or [])}, "
            f"favorite_cuisines={list(prefs['favorite_cuisines'] or [])}, "
            f"favorite_taste_profile={list(prefs['favorite_taste_profile'] or [])}, "
            f"avg_spice_preference={prefs['avg_spice_preference']}"
        )

        # ==========================================
        # HARD FILTERING
        # ==========================================
        # Only trigger if the session explicitly contains dietary restrictions
        # if prefs["dietary_restrictions"]:
        #     before = len(df_candidates)
        #     for restriction in prefs["dietary_restrictions"]:
        #         # Keep only products containing the exact restriction tag
        #         df_candidates = df_candidates[
        #             df_candidates["dietary_tags"]
        #             .astype(str)
        #             .str.contains(restriction, case=False, na=False)
        #         ]
        #     print(f"[Personalize] Session {session_id}: Hard filter applied — {before} → {len(df_candidates)} candidate(s) remaining.")

        # if df_candidates.empty:
        #     print(f"[Personalize] Session {session_id}: All candidates removed by hard filter, returning empty.")
        #     return []

        # ==========================================
        # SOFT BOOSTING
        # ==========================================
        def calculate_boost(row):
            boost = Decimal("0.0")

            # Matching Cuisine -> +0.15 points
            if (
                prefs["favorite_cuisines"]
                and row["cuisine_name"] in prefs["favorite_cuisines"]
            ):
                boost += Decimal("0.15")

            # Matching Taste Profile -> +0.10 points per match
            if prefs["favorite_taste_profile"]:
                for taste in prefs["favorite_taste_profile"]:
                    if taste in str(row["taste_profile"]):
                        boost += Decimal("0.1")

            # Matching Spice Level (tolerance <= 1) -> +0.05 points
            if pd.notna(prefs["avg_spice_preference"]) and pd.notna(row["spice_level"]):
                spice_pref = Decimal(str(prefs["avg_spice_preference"]))
                spice_level = Decimal(str(row["spice_level"]))
                if abs(spice_pref - spice_level) <= Decimal("1"):
                    boost += Decimal("0.05")

            return boost

        # Apply boosting logic
        df_candidates["boost_score"] = df_candidates.apply(calculate_boost, axis=1)
        df_candidates["final_hybrid_score"] = df_candidates.apply(
            lambda row: Decimal(str(row["base_score"])) + row["boost_score"], axis=1
        )
        print(
            f"[Personalize] Session {session_id}: Soft boost applied. Score range: "
            f"{df_candidates['final_hybrid_score'].min():.4f} – {df_candidates['final_hybrid_score'].max():.4f}"
        )

        # ==========================================
        # SORTING & DATABASE CACHING
        # ==========================================
        df_final = df_candidates.sort_values(
            by="final_hybrid_score", ascending=False
        ).head(top_k)

        # Setup metadata for caching
        model_version = "v2.0-basket-hybrid"
        expires_at = datetime.now() + timedelta(hours=4)
        reason_text = (
            f"Suggested based on current basket of {len(basket_product_ids)} items."
        )

        records_to_insert = []
        for rank, row in enumerate(df_final.itertuples(), start=1):
            records_to_insert.append(
                (
                    session_id,
                    row.product_b_id,
                    float(
                        row.avg_collaborative_score
                    ),  # Use AVG score from SQL grouping
                    float(row.avg_content_score),  # Use AVG score from SQL grouping
                    float(row.final_hybrid_score),
                    rank,
                    reason_text,
                    model_version,
                    expires_at,
                )
            )

        print(
            f"[Personalize] Session {session_id}: Preparing to upsert {len(records_to_insert)} item(s) to recommendations."
        )

        # Execute Upsert Operation
        if records_to_insert:
            with conn.cursor() as cur:
                # Upsert to accumulate score, keeping the highest hybrid_score
                # if the product was already recommended in this session.
                insert_query = """
                    INSERT INTO recommendations (
                        session_id, product_id, 
                        collaborative_score, content_score, hybrid_score, 
                        rank, reason, model_version, expires_at
                    )
                    VALUES %s
                    ON CONFLICT (session_id, product_id, model_version) DO UPDATE
                    SET 
                        hybrid_score = GREATEST(recommendations.hybrid_score, EXCLUDED.hybrid_score),
                        collaborative_score = EXCLUDED.collaborative_score,
                        content_score = EXCLUDED.content_score,
                        reason = EXCLUDED.reason,
                        expires_at = EXCLUDED.expires_at,
                        rank = EXCLUDED.rank;
                """
                execute_values(cur, insert_query, records_to_insert)
                conn.commit()
                print(
                    f"[Personalize] Session {session_id}: Upserted {len(records_to_insert)} item(s) to recommendations."
                )

        result = df_final[["product_b_id", "final_hybrid_score"]].to_dict("records")
        print(
            f"[Personalize] Session {session_id}: Returning {len(result)} recommendation(s) → {[r['product_b_id'] for r in result]}"
        )
        return result

    except Exception as e:
        print(f"[Personalize] Session {session_id}: ERROR — {e}")
        if conn:
            conn.rollback()
        return []
    finally:
        if conn:
            conn.close()
