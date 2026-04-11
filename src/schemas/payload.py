from typing import Optional, List

from pydantic import BaseModel


class ContentBasedRequest(BaseModel):
    """
    Request schema for content-based recommendation. It includes an optional `product_id`
    to specify the product for which recommendations are being requested, and a boolean
    `flag force_recalculate_all` to indicate whether to force recalculation of all
    recommendations, even if they are already cached.
    """

    product_id: Optional[str] = None
    force_recalculate_all: bool = False


class CollaborativeRequest(BaseModel):
    """
    Request schema for collaborative filtering recommendation. It includes a boolean flag
    `force_recalculate_all` to indicate whether to force recalculation of all recommendations,
    even if they are already cached, and an optional `top_k` parameter to specify how many
    similar items to retrieve for each product.
    """

    force_recalculate_all: bool = True
    top_k: Optional[int] = 20


class PersonalizeRequest(BaseModel):
    """
    Request schema for personalized recommendation. It includes a list of string `basket_product_ids`
    to specify the products in the basket for which recommendations are requested, and a string
    `session_id` to identify the user session. And an optional `top_k` to specify how many
    personalized recommendations to return.
    """

    session_id: str
    basket_product_ids: List[str]
    top_k: Optional[int] = 5


class IngredientRequest(BaseModel):
    """
    Request schema for ingredient forecast. It includes an int `forecast_days` to specify the number
    of days to get prediction for each ingredient.
    """

    forecast_days: int = 7
