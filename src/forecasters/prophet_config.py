# Prophet model configuration for POSY-ML

PROPHET_CONFIG = {
    # Width of the uncertainty intervals provided by Prophet (e.g., 0.95 for 95% confidence)
    "interval_width": 0.95,
    # Enable yearly seasonality
    "yearly_seasonality": True,
    # Enable weekly seasonality
    "weekly_seasonality": True,
    # Disable daily seasonality
    "daily_seasonality": False,
    # Country code for built-in public holidays
    "country_holidays": "VN",
    # List of extra regressors to add to the model
    "extra_regressors": ["is_weekend"],
}
