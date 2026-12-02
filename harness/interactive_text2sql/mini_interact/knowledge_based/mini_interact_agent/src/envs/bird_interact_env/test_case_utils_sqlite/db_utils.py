# db_utils.py
import os
import re
import subprocess
import sqlite3
import shutil
import signal
import threading
import time
from urllib.parse import quote
from .logger import log_section_header, log_section_footer, PrintLogger, NullLogger


# The data ends in February 2025, so a clock at today's date makes "the last year" match nothing.
# Every query sees this date as now, so agent and reference agree and runs repeat on any day.
FROZEN_NOW = "2025-04-01 00:00:00"
DATE_FUNCTIONS = ("date", "time", "datetime", "julianday", "strftime", "unixepoch")
# The PostgreSQL original sets statement_timeout to 60 seconds, which the SQLite port lacked
QUERY_TIME_LIMIT = 60.0
_builtin = threading.local()
# SQLite's keywords for the current moment, which no registered function can replace
CLOCK_KEYWORDS = {
    "current_timestamp": "datetime('now')",
    "current_date": "date('now')",
    "current_time": "time('now')",
}
# A string, a quoted identifier or a comment, which is copied unchanged, or one of the clock keywords
_SQL_TOKEN = re.compile(
    r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/"""
    r"""|\b(current_timestamp|current_date|current_time)\b""",
    re.IGNORECASE | re.DOTALL,
)


def freeze_clock_keywords(query):
    """Return the query with CURRENT_DATE, CURRENT_TIME and CURRENT_TIMESTAMP reading the frozen clock."""
    if not isinstance(query, str) or "current_" not in query.lower():
        return query
    return _SQL_TOKEN.sub(
        lambda m: CLOCK_KEYWORDS[m.group(1).lower()] if m.group(1) else m.group(0), query
    )


def _builtin_date_function(name):
    """Return a SQL date function that reads 'now' as FROZEN_NOW and otherwise acts as SQLite's."""
    def frozen(*args):
        if not hasattr(_builtin, "conn"):
            _builtin.conn = sqlite3.connect(":memory:")
        # SQLite reads a missing time value as now, so date() and strftime('%Y') need the frozen clock too
        if len(args) == (1 if name == "strftime" else 0):
            args = (*args, "now")
        values = [FROZEN_NOW if isinstance(a, str) and a.strip().lower() == "now" else a for a in args]
        placeholders = ", ".join("?" * len(values))
        return _builtin.conn.execute(f"SELECT {name}({placeholders})", values).fetchone()[0]
    return frozen


def register_sqlite_functions(conn):
    """Install SQL functions required by the Mini-Interact SQLite queries, including the frozen clock."""
    def regexp(pattern, value):
        if pattern is None or value is None:
            return None
        return int(re.search(pattern, str(value)) is not None)

    conn.create_function("regexp", 2, regexp, deterministic=True)
    for name in DATE_FUNCTIONS:
        conn.create_function(name, -1, _builtin_date_function(name), deterministic=True)


def open_database(db_path, timeout=30):
    """Open a task database as an immutable file and return the connection.

    Nothing writes to the task databases, so SQLite can skip locking and never needs the side files
    of a WAL-mode database, which lets a database such as BIRD's card_games open from a folder that
    cannot be written.
    """
    uri = f"file:{quote(os.path.abspath(str(db_path)))}?immutable=1"
    return sqlite3.connect(uri, uri=True, timeout=timeout)


def _first_rows(cursor, limit):
    """Return the first limit rows of the cursor's result and step through the rest without keeping them.

    Stepping through the remaining rows keeps the time limit and any error raised by a later row
    as fetchall had them, while memory holds only the kept rows instead of the whole result.
    """
    rows = cursor.fetchmany(limit)
    for _ in cursor:
        pass
    return rows


def perform_query_on_sqlite_databases(
    query, db_path, conn=None, query_timeout=30, return_column_count=False
):
    """
    Execute query on specified SQLite database, return (result, conn).
    Skip complex nested queries directly to avoid deadlock.

    Parameters:
        query_timeout: Timeout for single query (seconds), default 15 seconds
        return_column_count: Append the result column count, including for empty SELECTs.
    """
    MAX_ROWS = 10000
    need_to_close = False

    # Check query complexity, skip complex queries directly
    lower_q = query.strip().lower()
    if conn is None:
        conn = open_database(db_path, timeout=query_timeout)
        conn.execute(f"PRAGMA busy_timeout = {query_timeout * 1000}")  # Set busy wait timeout to query_timeout seconds
        need_to_close = True

    register_sqlite_functions(conn)
    # Every task on a database shares its file, so a write by one agent would change later tasks.
    # Nothing here switches the journal mode either, so a run leaves the file byte for byte as it was.
    conn.execute("PRAGMA query_only = ON")

    cursor = conn.cursor()

    try:

        start_time = time.time()
        deadline = time.monotonic() + QUERY_TIME_LIMIT
        # SQLite calls this every 10,000 steps, and a nonzero return interrupts the query
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        cursor.execute(freeze_clock_keywords(query))

        if lower_q.startswith(('select', 'with')):
            result = _first_rows(cursor, MAX_ROWS)
        else:
            conn.commit()
            try:
                result = _first_rows(cursor, MAX_ROWS)
            except Exception:
                result = None


        if return_column_count:
            column_count = len(cursor.description) if cursor.description is not None else None
            return result, conn, column_count
        return (result, conn)

    except sqlite3.OperationalError as e:
        # print(f"[ERROR] SQLite OperationalError: {e}")
        conn.rollback()
        raise e
    except Exception as e:
        # print(f"[ERROR] Query failed: {e}")
        conn.rollback()
        raise e
    finally:
        conn.set_progress_handler(None, 0)
        cursor.close()
        if need_to_close:
            pass


def execute_queries(
    queries, db_path, conn, logger=None, section_title="", return_error=False,
    return_column_count=False
):
    """
    Execute query list using the same connection.
    Optionally append the last query's column count after the existing return values.
    """
    if logger is None:
        logger = NullLogger()

    log_section_header(section_title, logger)
    query_result = None
    execution_error = False
    timeout_error = False
    column_count = None

    error_message = ""
    if isinstance(queries, str):
        queries = [queries]

    for i, query in enumerate(queries):
        try:
            logger.info(f"Executing query {i+1}/{len(queries)}: {query[:100]}... on {db_path}")

            query_result, conn, column_count = perform_query_on_sqlite_databases(
                query, db_path, conn=conn, query_timeout=30, return_column_count=True
            )

        except sqlite3.OperationalError as e:
            error_str = str(e).lower()
            if "database is locked" in error_str or "timeout" in error_str or "complex query skipped" in error_str or "interrupted" in error_str:
                logger.error(f"Timeout/Skip error executing query {i+1}: {e}")
                error_message += f"Timeout/Skip error executing query {i+1}: {e}\n"
                timeout_error = True
            else:
                logger.error(f"OperationalError executing query {i+1}: {e}")
                error_message += f"OperationalError executing query {i+1}: {e}\n"
                execution_error = True
            break

        except sqlite3.Error as e:
            logger.error(f"SQLite Error executing query {i+1}: {e}")
            error_message += f"SQLite Error executing query {i+1}: {e}\n"
            execution_error = True
            break

        except Exception as e:
            logger.error(f"Generic error executing query {i+1}: {e}")
            error_message += f"Generic error executing query {i+1}: {e}\n"
            execution_error = True
            break

        finally:
            logger.info(f"[{section_title}] DB: {db_path}, conn info: {conn}")

        if execution_error or timeout_error:
            break

    log_section_footer(logger)
    result = (query_result, execution_error, timeout_error)
    if return_error:
        result += (error_message,)
    if return_column_count:
        result += (column_count,)
    return result



def close_sqlite_connection(db_path, conn):
    """
    Close SQLite connection
    """
    if conn:
        conn.close()


def get_connection_for_phase(db_path, logger):
    """
    Get new connection for specific phase
    """
    logger.info(f"Acquiring dedicated connection for phase on db: {db_path}")
    result, conn = perform_query_on_sqlite_databases("SELECT 1", db_path, conn=None)
    return conn


def reset_and_restore_database(db_path, pg_password, logger):
    """
    Reset database by copying from template
    """
    # Original logic: extract "alien" from "alien_ephemeral_1.sqlite"
    # This line has issue:
    # base_db_name = os.path.basename(db_path).replace(".sqlite", "").split("_process_")[0]

    # Fix: correctly extract base database name
    filename = os.path.basename(db_path)  # alien_ephemeral_1.sqlite
    base_db_name = filename.replace(".sqlite", "")  # alien_ephemeral_1

    # If it's ephemeral database, extract base name
    if "_ephemeral_" in base_db_name:
        base_db_name = base_db_name.split("_ephemeral_")[0]  # alien
    elif "_process_" in base_db_name:
        base_db_name = base_db_name.split("_process_")[0]

    template_db_path = os.path.join(
        os.path.dirname(db_path), f"{base_db_name}_template.sqlite"
    )

    logger.info(f"Resetting database {db_path} using template {template_db_path}")
    logger.info(f"Base DB name extracted: {base_db_name}")

    # Check if template file exists
    if not os.path.exists(template_db_path):
        logger.error(f"Template database not found: {template_db_path}")

        # List all files in directory to help debug
        db_dir = os.path.dirname(db_path)
        try:
            files_in_dir = os.listdir(db_dir)
            logger.info(f"Files in directory {db_dir}: {files_in_dir}")

            # Look for possible template files
            template_files = [f for f in files_in_dir if f.endswith("_template.sqlite")]
            if template_files:
                # Use first template file found
                template_db_path = os.path.join(db_dir, template_files[0])
                logger.info(f"Using found template file: {template_db_path}")
            else:
                # If no template file, look for main database file
                main_db_files = [
                    f for f in files_in_dir if f == f"{base_db_name}.sqlite"
                ]
                if main_db_files:
                    main_db_path = os.path.join(db_dir, main_db_files[0])
                    logger.info(
                        f"No template found, using main database: {main_db_path}"
                    )
                    template_db_path = main_db_path
                else:
                    raise FileNotFoundError(
                        f"No suitable database file found in {db_dir}"
                    )
        except Exception as e:
            logger.error(f"Error listing directory {db_dir}: {e}")
            raise

    # 1) Delete existing database
    if os.path.exists(db_path):
        os.remove(db_path)
        logger.info(f"Database {db_path} removed.")

    # 2) Copy from template
    shutil.copy2(template_db_path, db_path)
    logger.info(
        f"Database {db_path} created from template {template_db_path} successfully."
    )


def create_ephemeral_db_copies(db_path, base_db_names, num_copies, pg_password, logger):
    """
    Create num_copies ephemeral copies for each base database
    Return dictionary: {base_db: [ephemeral1_path, ephemeral2_path, ...], ...}
    """
    ephemeral_db_pool = {}

    for base_db in base_db_names:
        base_template_path = f"{db_path}/{base_db}/{base_db}_template.sqlite"

        # Check and debug path
        logger.info(f"Looking for template: {base_template_path}")

        if not os.path.exists(base_template_path):
            logger.warning(f"Template database not found: {base_template_path}")

            # Debug: list directory content
            db_dir = f"{db_path}/{base_db}"
            if os.path.exists(db_dir):
                files = os.listdir(db_dir)
                logger.info(f"Files in {db_dir}: {files}")

                # Look for template files
                template_candidates = [
                    f for f in files if "template" in f and f.endswith(".sqlite")
                ]
                if template_candidates:
                    base_template_path = os.path.join(db_dir, template_candidates[0])
                    logger.info(f"Using template candidate: {base_template_path}")
                else:
                    # Look for main database file
                    main_db_candidates = [f for f in files if f == f"{base_db}.sqlite"]
                    if main_db_candidates:
                        base_template_path = os.path.join(db_dir, main_db_candidates[0])
                        logger.info(
                            f"Using main database as template: {base_template_path}"
                        )
                    else:
                        logger.error(f"No suitable database file found for {base_db}")
                        continue
            else:
                logger.error(f"Database directory does not exist: {db_dir}")
                continue

        ephemeral_db_pool[base_db] = []

        for i in range(1, num_copies + 1):
            ephemeral_name = f"{db_path}/{base_db}/{base_db}_ephemeral_{i}.sqlite"

            # If already exists, delete first
            if os.path.exists(ephemeral_name):
                os.remove(ephemeral_name)

            # Copy from template
            logger.info(
                f"Creating ephemeral db {ephemeral_name} from {base_template_path}..."
            )
            try:
                shutil.copy2(base_template_path, ephemeral_name)
                ephemeral_db_pool[base_db].append(ephemeral_name)
                logger.info(f"Successfully created {ephemeral_name}")
            except Exception as e:
                logger.error(f"Failed to create ephemeral db {ephemeral_name}: {e}")

        logger.info(
            f"For base_db={base_db}, ephemeral db list = {ephemeral_db_pool[base_db]}"
        )

    return ephemeral_db_pool


def drop_ephemeral_dbs(ephemeral_db_pool_dict, pg_password, logger):
    """
    Delete all ephemeral databases created during script execution
    """
    logger.info("=== Cleaning up ephemeral databases ===")
    for base_db, ephemeral_list in ephemeral_db_pool_dict.items():
        for ephemeral_db_path in ephemeral_list:
            if os.path.exists(ephemeral_db_path):
                logger.info(f"Dropping ephemeral db: {ephemeral_db_path}")
                try:
                    os.remove(ephemeral_db_path)
                except Exception as e:
                    logger.error(
                        f"Failed to drop ephemeral db {ephemeral_db_path}: {e}"
                    )
