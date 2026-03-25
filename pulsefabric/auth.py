"""Basic HTTP authentication middleware for the PulseFabric dashboard.

Wraps a Flask/Dash app with HTTP Basic Auth.  Credentials are read from
environment variables ``PULSEFABRIC_USER`` and ``PULSEFABRIC_PASS``.
When both are set, the middleware is active; otherwise it is a no-op.

Usage::

    app = create_app(db_path)
    apply_auth(app)          # only activates if env vars are set
    app.run(...)
"""

from __future__ import annotations

import hmac
import os
from functools import wraps

from flask import Response, request


def _check_auth(username: str, password: str) -> bool:
    """Constant-time comparison against expected credentials."""
    expected_user = os.environ.get("PULSEFABRIC_USER", "")
    expected_pass = os.environ.get("PULSEFABRIC_PASS", "")
    return (
        hmac.compare_digest(username, expected_user)
        and hmac.compare_digest(password, expected_pass)
    )


def _unauthorized():
    return Response(
        "Authentication required.\n",
        401,
        {"WWW-Authenticate": 'Basic realm="PulseFabric"'},
    )


def apply_auth(app) -> None:
    """Attach HTTP Basic Auth to a Dash app's underlying Flask server.

    Only active when both ``PULSEFABRIC_USER`` and ``PULSEFABRIC_PASS``
    environment variables are set and non-empty.
    """
    user = os.environ.get("PULSEFABRIC_USER", "")
    pwd = os.environ.get("PULSEFABRIC_PASS", "")
    if not user or not pwd:
        return  # no-op: auth not configured

    server = app.server  # Flask instance

    @server.before_request
    def _require_auth():
        auth = request.authorization
        if not auth or not _check_auth(auth.username, auth.password):
            return _unauthorized()
