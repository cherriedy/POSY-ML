import asyncio
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, BackgroundTasks

from src.forecasters.prophet_engine import run_prophet_forecasting_batch
from src.recommenders.collaborative import train_collaborative_filtering
from src.recommenders.content_based import train_content_based
from src.recommenders.personalize import generate_personalized_recommendation
from src.schemas.payload import (
    ContentBasedRequest,
    CollaborativeRequest,
    PersonalizeRequest,
    IngredientRequest,
)

# Load environment variables from .env file
load_dotenv()

@asynccontextmanager
async def lifespan(_: FastAPI):
    """
    FastAPI lifespan event handler to run training pipelines on startup.
    """
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, train_content_based)
    await loop.run_in_executor(None, train_collaborative_filtering)
    await loop.run_in_executor(None, run_prophet_forecasting_batch)
    yield


env = os.environ.get("ENV", "prod")
if env == "dev":
    app = FastAPI(
        title="Food Recommendation API",
        description="AI Microservice for Content-Based and Collaborative Filtering",
        version="1.0.0",
        lifespan=lifespan,
    )
else:
    app = FastAPI(
        title="Food Recommendation API",
        description="AI Microservice for Content-Based and Collaborative Filtering",
        version="1.0.0",
    )


# ==========================================
# RECOMMENDATIONS
# ==========================================
@app.post("/api/recommend/content-based")
def trigger_content_based(req: ContentBasedRequest, bg_tasks: BackgroundTasks):
    """
    This API is called by NestJS whenever a new product is created or updated.
    Uses BackgroundTasks to respond immediately to NestJS, freeing the main
    thread while the AI continues processing in the background.
    """
    if req.force_recalculate_all or req.product_id:
        # Add the train_content_based function to the background task queue
        bg_tasks.add_task(train_content_based)

        return {
            "status": "success",
            "message": "Request received. Content-Based training is running in the background!",
        }

    return {
        "status": "error",
        "message": "Please provide product_id or set force_recalculate_all=True",
    }


@app.post("/api/recommend/collaborative")
def trigger_collaborative(req: CollaborativeRequest, bg_tasks: BackgroundTasks):
    """
    This API is intended to be called by a scheduled task (e.g., a cron job) to periodically
    retrain the collaborative filtering model. It accepts a top_k parameter to specify how many
    similar items to calculate for each product, and a force_recalculate_all flag to determine
    whether to proceed with retraining regardless of existing data. The use of BackgroundTasks
    allows the API to respond immediately while the potentially time-consuming training process
    runs asynchronously in the background.
    """
    if req.force_recalculate_all:
        bg_tasks.add_task(train_collaborative_filtering, top_k=req.top_k)

        return {
            "status": "success",
            "message": f"Request received. ALS training is running in the background with top_k={req.top_k}!",
        }

    return {
        "status": "ignored",
        "message": "The force_recalculate_all flag is False, skipping collaborative filtering retraining.",
    }


@app.post("/api/recommend/personalize")
def trigger_personalize(req: PersonalizeRequest):
    """
    This API is called by NestJS when a user views a product detail page. It generates personalized
    recommendations based on the user's session history and the currently viewed product. The API
    returns the recommendations immediately without using BackgroundTasks, as the response is needed
    in real-time to display on the frontend. The function generate_personalized_recommendation is called
    directly, and any exceptions are caught to ensure that the API responds gracefully in case of errors.
    """
    try:
        # Call the function directly (do not use BackgroundTasks because we need to return the result immediately)
        recommendations = generate_personalized_recommendation(
            session_id=req.session_id,
            basket_product_ids=req.basket_product_ids,
            top_k=req.top_k,
        )

        return {
            "status": "success",
            "message": "Personalized recommendations generated successfully.",
            "data": recommendations,
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"System error while generating recommendations: {str(e)}",
        }


# ==========================================
# INGREDIENTS
# ==========================================
@app.post("/api/forecast/ingredients", tags=["Inventory Forecasting"], status_code=200)
def trigger_ingredient_forecast(
    req: IngredientRequest, background_tasks: BackgroundTasks
):
    """
    Trigger the ingredient usage forecasting pipeline using Facebook Prophet.

    This endpoint is intended to be called by a NestJS Cronjob or the Admin Dashboard to forecast
    ingredient usage for the next N days. It schedules the forecasting process as a background task,
    allowing the API to respond immediately with a processing status while the actual forecasting
    runs asynchronously. The number of days to forecast is specified in the request payload.
    """
    background_tasks.add_task(run_prophet_forecasting_batch, req.forecast_days)

    return {
        "status": "processing",
        "message": f"Prophet forecasting pipeline started for the next {req.forecast_days} days.",
    }


# Start the server if running main.py file
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
