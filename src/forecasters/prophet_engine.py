import logging
import os

import pandas as pd
import prophet
from prophet import Prophet
from psycopg2.extras import execute_values

from src.core.database import get_connection
from src.forecasters.prophet_config import PROPHET_CONFIG

logger = logging.getLogger(__name__)

# Limit threads for underlying math libraries (NumPy/OpenBLAS) to prevent CPU thrashing
# This is crucial when running background tasks in production environments (like Docker)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


def run_prophet_forecasting_batch(forecast_days: int = 7):
    """
    Core engine for Time-Series Forecasting using Facebook Prophet.

    Workflow:
    1. Scans for active ingredients with sufficient historical data (>= 14 records).
    2. Loops through each eligible ingredient.
    3. Builds and fits a Univariate Time-Series model with holiday and weekend regressors.
    4. Predicts future usage and bounds (yhat, lower, upper).
    5. Batch upserts the predictions into the database for NestJS to consume.
    """
    print("Initializing Facebook Prophet Batch Forecasting...")
    conn = get_connection()

    try:
        # ==========================================
        # STEP 1: IDENTIFY ELIGIBLE INGREDIENTS
        # ==========================================
        # Prophet requires sufficient data points to detect weekly seasonality reliably.
        # We filter out newly added ingredients to prevent noisy, inaccurate predictions.
        ingredient_query = """
            SELECT ingredient_id 
            FROM ingredient_usages 
            GROUP BY ingredient_id 
            HAVING COUNT(id) >= 14;
        """

        with conn.cursor() as cur:
            cur.execute(ingredient_query)
            ingredients = cur.fetchall()

        if not ingredients:
            print("Not enough historical data to run Prophet forecasting. Aborting.")
            return

        print(f"Found {len(ingredients)} ingredients ready for forecasting.")

        # Assign model version programmatically based on Prophet version and config
        model_version = f"prophet-{prophet.__version__}"

        # ==========================================
        # STEP 2: LOOP AND TRAIN INDIVIDUAL MODELS
        # ==========================================
        for (ingredient_id,) in ingredients:
            try:
                # 2.1 Fetch historical usage data formatted for Prophet (ds, y)
                history_query = f"""
                    SELECT usage_date AS ds, quantity_used AS y, is_weekend
                    FROM ingredient_usages
                    WHERE ingredient_id = '{ingredient_id}'
                    ORDER BY usage_date ASC;
                """

                with conn.cursor() as cur:
                    cur.execute(history_query)
                    rows = cur.fetchall()
                    col_names = [desc[0] for desc in cur.description]

                df_history = pd.DataFrame(rows, columns=col_names)

                # 2.2 Configure and Train the Prophet Model
                model = Prophet(
                    interval_width=PROPHET_CONFIG["interval_width"],
                    yearly_seasonality=PROPHET_CONFIG["yearly_seasonality"],
                    weekly_seasonality=PROPHET_CONFIG["weekly_seasonality"],
                    daily_seasonality=PROPHET_CONFIG["daily_seasonality"],
                )

                # Incorporate country holidays from config
                model.add_country_holidays(
                    country_name=PROPHET_CONFIG["country_holidays"]
                )

                # Add Extra Regressors from config
                for reg in PROPHET_CONFIG["extra_regressors"]:
                    model.add_regressor(reg)

                # Fit the model to historical data
                model.fit(df_history)

                # 2.3 Predict the Future
                future = model.make_future_dataframe(periods=forecast_days)
                future["is_weekend"] = future["ds"].dt.dayofweek.isin([5, 6])

                forecast = model.predict(future)

                # 2.4 Filter and Prepare Data for Upsert
                # Convert to Timestamp to ensure compatible comparison with datetime64[s]
                last_historical_date = pd.Timestamp(df_history["ds"].max())
                future_forecast = forecast[forecast["ds"] > last_historical_date]

                records_to_insert = []
                for _, row in future_forecast.iterrows():
                    # Ensure no negative predictions (impossible inventory states)
                    predicted_val = max(0.0, float(row["yhat"]))
                    lower_val = max(0.0, float(row["yhat_lower"]))
                    upper_val = max(0.0, float(row["yhat_upper"]))

                    records_to_insert.append(
                        (
                            str(ingredient_id),
                            row["ds"].date(),
                            predicted_val,
                            lower_val,
                            upper_val,
                            0.95,
                            model_version,
                        )
                    )

                # 2.5 Batch Upsert into PostgreSQL
                if records_to_insert:
                    upsert_query = """
                        INSERT INTO ingredient_forecasts (
                            ingredient_id, forecast_date, predicted_usage, 
                            lower_bound, upper_bound, confidence_level, model_version
                        )
                        VALUES %s
                        ON CONFLICT (ingredient_id, forecast_date) DO UPDATE
                        SET 
                            predicted_usage = EXCLUDED.predicted_usage,
                            lower_bound = EXCLUDED.lower_bound,
                            upper_bound = EXCLUDED.upper_bound,
                            model_version = EXCLUDED.model_version;
                    """
                    with conn.cursor() as cur:
                        execute_values(cur, upsert_query, records_to_insert)
                        conn.commit()

            except Exception as e:
                print(f"Failed to forecast for ingredient {ingredient_id}: {e}")
                if conn:
                    conn.rollback()
                continue

        print("Prophet Batch Forecasting completed successfully.")

    except Exception as e:
        print(f"Critical error in Prophet pipeline: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()
