"""Local SQLite storage for pseudonymous, model-specific palm templates."""

import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .matching import unit_vector

DATABASE = Path("artifacts/enrollment/templates.sqlite3")


def open_database(path=DATABASE):
    """Create a private database and return a connection to the template table."""
    path = Path(path)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        file = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular local enrollment database.")
    else:
        os.close(file)
    path.chmod(0o600)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA secure_delete = ON")
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS templates (
                    enrollment_id TEXT NOT NULL,
                    palm_side TEXT NOT NULL CHECK(palm_side IN ('left', 'right')),
                    model_version TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_utc TEXT NOT NULL,
                    PRIMARY KEY(enrollment_id, palm_side, model_version)
                )
                """
            )
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def validate_id(enrollment_id):
    """Return a short research alias without whitespace or personal metadata."""
    clean = enrollment_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", clean):
        raise ValueError("Use a 1–40 character study alias with letters, numbers, underscores or dashes.")
    return clean


def enroll(enrollment_id, side, model_version, embedding, *, replace=False, path=DATABASE):
    """Store one unit vector, optionally replacing the same alias, side and checkpoint."""
    enrollment_id = validate_id(enrollment_id)
    if side not in {"left", "right"}:
        raise ValueError("Choose a palm side.")
    vector = unit_vector(embedding).astype("<f4")
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conflict = ""
    if replace:
        conflict = """
            ON CONFLICT (enrollment_id, palm_side, model_version)
            DO UPDATE SET embedding=excluded.embedding, created_utc=excluded.created_utc
        """
    with closing(open_database(path)) as connection, connection:
        try:
            connection.execute(
                f"INSERT INTO templates VALUES (?, ?, ?, ?, ?) {conflict}",
                (enrollment_id, side, model_version, vector.tobytes(), created),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("This alias and palm side already have a template for this checkpoint.") from error


def retrieve(enrollment_id, side, model_version, *, path=DATABASE):
    """Return the stored vector for the exact checkpoint or None for an unknown claim."""
    enrollment_id = validate_id(enrollment_id)
    with closing(open_database(path)) as connection:
        row = connection.execute(
            "SELECT embedding FROM templates WHERE enrollment_id=? AND palm_side=? AND model_version=?",
            (enrollment_id, side, model_version),
        ).fetchone()
    return None if row is None else np.frombuffer(row[0], dtype="<f4").copy()


def delete_enrollment(enrollment_id, side, *, path=DATABASE):
    """Delete every model version of one alias and palm side and return the count."""
    enrollment_id = validate_id(enrollment_id)
    with closing(open_database(path)) as connection, connection:
        return connection.execute(
            "DELETE FROM templates WHERE enrollment_id=? AND palm_side=?",
            (enrollment_id, side),
        ).rowcount


def delete_all(*, path=DATABASE):
    """Delete all enrollment templates and return how many were removed."""
    with closing(open_database(path)) as connection, connection:
        return connection.execute("DELETE FROM templates").rowcount
