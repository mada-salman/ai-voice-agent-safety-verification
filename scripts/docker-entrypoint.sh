#!/bin/sh
set -eu

if [ "${RUN_MIGRATIONS:-false}" = "true" ]; then
    echo "Running Alembic database migrations..."
    alembic upgrade head
fi

exec "$@"
