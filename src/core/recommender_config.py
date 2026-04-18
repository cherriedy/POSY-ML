# =================================================================
# INTERACTION SCORE WEIGHTS (Implicit Feedback)
# These weights determine how much each action contributes
# to the final interaction_score (0.0 to 1.0)
# =================================================================
WEIGHT_VIEW = 0.10  # Customer just looked at the product
WEIGHT_ORDER = 0.50  # Customer decided to buy (Strong signal)
WEIGHT_QUANTITY = 0.15  # Additional weight for each unit ordered

# =================================================================
# HYBRID RECOMMENDATION WEIGHTS
# These determine the balance between Content-Based (Product attributes)
# and Collaborative Filtering (User behavior)
# =================================================================
HYBRID_CONTENT_WEIGHT = 0.40  # 40% based on ingredients/category
HYBRID_COLLABORATIVE_WEIGHT = 0.60  # 60% based on "People also bought"

# =================================================================
# MODEL HYPERPARAMETERS
# =================================================================
ALS_FACTORS = 50  # Number of latent features (hidden patterns)
ALS_ITERATIONS = 20  # Training cycles
ALS_REGULARIZATION = 0.1
MIN_SCORE_THRESHOLD = 0.05  # Ignore interactions below this score
SIMILARITY_MIN_LIMIT = 0.1  # Minimum similarity score to save to DB
