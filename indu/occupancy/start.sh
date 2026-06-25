#!/usr/bin/env sh
set -eu

cd "$(dirname "$0")"

docker compose up --build -d

printf '\nStack started. Links:\n'
printf 'Frontend:     http://localhost:8080\n'
printf 'Backend API:  http://localhost:8000\n'
printf 'Backend docs: http://localhost:8000/docs\n'
printf 'ML API:       http://localhost:8001\n'
printf 'ML docs:      http://localhost:8001/docs\n\n'
printf 'Stop it with: docker compose down\n'
