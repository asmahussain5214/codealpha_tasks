
import sqlite3
import uuid

from pathlib import Path
from datetime import datetime, timezone


# ==================================================
# DATABASE CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_DIR = PROJECT_ROOT / "database"

DATABASE_PATH = DATABASE_DIR / "credora_history.db"


# ==================================================
# DATABASE CONNECTION
# ==================================================

def get_connection():

    DATABASE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


# ==================================================
# INITIALIZE DATABASE
# ==================================================

def initialize_database():

    with get_connection() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                created_at TEXT NOT NULL,

                model_name TEXT NOT NULL,

                classification TEXT NOT NULL,

                good_probability REAL NOT NULL,

                bad_probability REAL NOT NULL,

                comparison_id TEXT
            )
            """
        )

        # Backwards-compatible migration for existing databases.

        columns = connection.execute(
            "PRAGMA table_info(prediction_history)"
        ).fetchall()

        column_names = {
            column["name"]
            for column in columns
        }

        if "comparison_id" not in column_names:

            connection.execute(
                """
                ALTER TABLE prediction_history
                ADD COLUMN comparison_id TEXT
                """
            )

        connection.commit()


# ==================================================
# SAVE ONE PREDICTION
# ==================================================

def save_prediction(result, comparison_id=None):

    initialize_database()

    timestamp = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    with get_connection() as connection:

        cursor = connection.execute(
            """
            INSERT INTO prediction_history (
                created_at,
                model_name,
                classification,
                good_probability,
                bad_probability,
                comparison_id
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                result["model"],
                result["result"],
                result["good_probability"],
                result["bad_probability"],
                comparison_id,
            ),
        )

        connection.commit()

        return cursor.lastrowid


# ==================================================
# SAVE MODEL COMPARISON
# ==================================================

def save_comparison(results):

    if not isinstance(results, list) or len(results) != 3:

        raise ValueError(
            "A model comparison must contain exactly three results."
        )

    comparison_id = str(uuid.uuid4())

    timestamp = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    initialize_database()

    saved_ids = []

    with get_connection() as connection:

        try:

            for result in results:

                cursor = connection.execute(
                    """
                    INSERT INTO prediction_history (
                        created_at,
                        model_name,
                        classification,
                        good_probability,
                        bad_probability,
                        comparison_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        result["model"],
                        result["result"],
                        result["good_probability"],
                        result["bad_probability"],
                        comparison_id,
                    ),
                )

                saved_ids.append(cursor.lastrowid)

            connection.commit()

        except Exception:

            connection.rollback()

            raise

    return {
        "comparison_id": comparison_id,
        "saved_ids": saved_ids,
    }


# ==================================================
# FETCH PREDICTION HISTORY
# ==================================================

def get_predictions():

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                created_at,
                model_name,
                classification,
                good_probability,
                bad_probability,
                comparison_id

            FROM prediction_history

            ORDER BY id DESC
            """
        ).fetchall()

    return [
        dict(row)
        for row in rows
    ]


# ==================================================
# CLEAR PREDICTION HISTORY
# ==================================================

def clear_predictions():

    initialize_database()

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM prediction_history"
        )

        connection.commit()


# ==================================================
# COUNT PREDICTIONS
# ==================================================

def count_predictions():

    initialize_database()

    with get_connection() as connection:

        result = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM prediction_history
            """
        ).fetchone()

    return result["total"]
