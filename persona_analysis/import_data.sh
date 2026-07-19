#!/bin/bash

# Configuration
CONTAINER_NAME="pa_analytics_db"
DB_USER=${DB_USER:-"analyst"}
DB_NAME=${1:-"sim_analysis_large"}
DUMP_FILE=${2}

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

if [ -z "$DUMP_FILE" ]; then
    echo "Usage: ./import_data.sh [DB_NAME] [PATH_TO_DUMP_FILE]"
    echo "Example: ./import_data.sh sim_analysis_large ../data/dump.sql"
    exit 1
fi

if ! [ -f "$DUMP_FILE" ]; then
    echo -e "${RED}Error: File '$DUMP_FILE' not found!${NC}"
    exit 1
fi

echo -e "${GREEN}Starting Docker-based Ingestion...${NC}"
echo "Container: $CONTAINER_NAME"
echo "Target DB: $DB_NAME"
echo "Dump File: $DUMP_FILE"

# 1. Check Container
if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo -e "${RED}Error: Container '$CONTAINER_NAME' is not running.${NC}"
    echo "Please run: docker compose up -d analytics_db"
    exit 1
fi

# 2. Copy Dump File
echo "Copying dump file to container..."
DUMP_FILENAME=$(basename "$DUMP_FILE")
docker cp "$DUMP_FILE" "$CONTAINER_NAME:/tmp/$DUMP_FILENAME"

# 3. Create Database
echo "Managing Database..."
# Check if DB exists
DB_EXISTS=$(docker exec "$CONTAINER_NAME" psql -U "$DB_USER" -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$DB_NAME'")

if [ "$DB_EXISTS" == "1" ]; then
    echo "Database '$DB_NAME' already exists."
    read -p "Do you want to overwrite it? (drop/keep) [keep]: " choice
    if [ "$choice" == "drop" ]; then
        echo "Dropping '$DB_NAME'..."
        # Terminate connections first
        docker exec "$CONTAINER_NAME" psql -U "$DB_USER" -d postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '$DB_NAME';" >/dev/null 2>&1
        docker exec "$CONTAINER_NAME" dropdb -U "$DB_USER" "$DB_NAME"
        docker exec "$CONTAINER_NAME" createdb -U "$DB_USER" "$DB_NAME"
        echo "Re-created '$DB_NAME'."
    else
        echo "Keeping existing DB. Import might fail on duplicates."
    fi
else
    echo "Creating database '$DB_NAME'..."
    docker exec "$CONTAINER_NAME" createdb -U "$DB_USER" "$DB_NAME"
fi

# 4. Import Data
echo -e "${GREEN}Importing data inside container...${NC}"
START_TIME=$(date +%s)

# Determine extension
extension="${DUMP_FILENAME##*.}"

if [ "$extension" == "sql" ]; then
    docker exec "$CONTAINER_NAME" psql -U "$DB_USER" -d "$DB_NAME" -f "/tmp/$DUMP_FILENAME"
else
    echo "Attempting pg_restore..."
    if ! docker exec "$CONTAINER_NAME" pg_restore -U "$DB_USER" -d "$DB_NAME" -v "/tmp/$DUMP_FILENAME"; then
        echo "pg_restore failed, trying psql..."
        docker exec "$CONTAINER_NAME" psql -U "$DB_USER" -d "$DB_NAME" -f "/tmp/$DUMP_FILENAME"
    fi
fi

STATUS=$?
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

# Cleanup
echo "Cleaning up temp file..."
docker exec "$CONTAINER_NAME" rm "/tmp/$DUMP_FILENAME"

if [ $STATUS -eq 0 ]; then
    echo -e "${GREEN}Import Success! Took $DURATION seconds.${NC}"
    echo "To run analysis:"
    echo "export DB_NAME=$DB_NAME"
    echo "export DB_PORT=5441"
    echo "uv run persona_analysis/analyze_personas.py"
else
    echo -e "${RED}Import Failed with status $STATUS.${NC}"
fi
