import hashlib
import os

from dotenv import load_dotenv

from mysql_data import _connect, get_mysql_config
from seed_prebuilt_mysql import seed_prebuilt_datasets


def main() -> None:
    load_dotenv()
    seed_user = os.environ.get("SEED_DB_USER", "").strip()
    seed_password = os.environ.get("SEED_DB_PASSWORD", "")
    if not seed_user or not seed_password:
        raise ValueError("Set SEED_DB_USER and SEED_DB_PASSWORD for scheduled imports.")
    environment = dict(os.environ)
    environment["DB_USER"] = seed_user
    environment["DB_PASSWORD"] = seed_password
    config = get_mysql_config(environment, require_database=True)
    connection = _connect(config)
    database_hash = hashlib.sha256(
        str(config["database"]).encode("utf-8")
    ).hexdigest()[:32]
    lock_name = f"dataset-import:{database_hash}"
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT GET_LOCK(%s, 0)", (lock_name,))
            lock_result = cursor.fetchone()
            if not lock_result or lock_result[0] != 1:
                print("Another dataset import is already running; skipping this schedule.")
                return
        finally:
            cursor.close()

        try:
            seed_prebuilt_datasets()
        finally:
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT RELEASE_LOCK(%s)", (lock_name,))
                connection.commit()
            finally:
                cursor.close()
    finally:
        connection.close()


if __name__ == "__main__":
    main()
