import os

import psycopg2
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    # Establish a connection to the PostgresSQL database using the DATABASE_URL environment variable
    return psycopg2.connect(os.getenv("DATABASE_URL"))
