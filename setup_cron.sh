#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=$(which python3)
VENV_PATH="$SCRIPT_DIR/.venv"

echo "📋 India data spine cron setup"
echo "=============================="

if [ ! -d "$VENV_PATH" ]; then
    echo "❌ Virtual environment not found at $VENV_PATH"
    echo "Please run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
    exit 1
fi

CRON_WRAPPER="$SCRIPT_DIR/run_analysis.sh"
cat > "$CRON_WRAPPER" << 'EOF'
#!/bin/bash
# Wrapper script for cron to run daily stock analysis

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="$SCRIPT_DIR/.venv"

# Load environment variables from .env
if [ -f "$SCRIPT_DIR/.env" ]; then
    set -a
    source "$SCRIPT_DIR/.env"
    set +a
fi

# Activate virtual environment and run analysis
source "$VENV_PATH/bin/activate"
cd "$SCRIPT_DIR"

# Run the main analysis and log output
python3 cli.py ingest-daily >> "$SCRIPT_DIR/cron_logs/ingest_$(date +%Y-%m-%d).log" 2>&1
# Fund facts change monthly at most: refresh on Sundays.
if [ "$(date +%u)" = "7" ]; then
    python3 cli.py ingest-meta >> "$SCRIPT_DIR/cron_logs/ingest_$(date +%Y-%m-%d).log" 2>&1
fi
python3 cli.py alerts --fetch-announcements >> "$SCRIPT_DIR/cron_logs/ingest_$(date +%Y-%m-%d).log" 2>&1

echo "✅ Analysis completed at $(date)" >> "$SCRIPT_DIR/cron_logs/ingest_$(date +%Y-%m-%d).log"
EOF

chmod +x "$CRON_WRAPPER"
echo "✅ Created wrapper script: $CRON_WRAPPER"

mkdir -p "$SCRIPT_DIR/cron_logs"
echo "✅ Created logs directory: $SCRIPT_DIR/cron_logs"

echo ""
echo "📅 Cron Job Setup Instructions"
echo "==============================="
echo ""
echo "Add this line to your crontab (machine clock in IST):"
echo ""
echo "   Daily at 11:30 PM IST, after AMFI publishes NAVs (~9-11 PM):"
echo "   30 23 * * * $CRON_WRAPPER"
echo ""
echo "If the machine clock is UTC, use 18:00 UTC instead:"
echo "   0 18 * * * $CRON_WRAPPER"
echo ""
echo "Set DISCORD_BOT_TOKEN and DISCORD_USER_ID in .env: alerts arrive as a private DM."
echo ""
echo "─────────────────────────────────────────"
echo ""
echo "To edit crontab, run:"
echo "   crontab -e"
echo ""
echo "To view existing crontab:"
echo "   crontab -l"
echo ""
echo "To remove all cron jobs:"
echo "   crontab -r"
echo ""
echo "Logs will be saved to:"
echo "   $SCRIPT_DIR/cron_logs/ingest_YYYY-MM-DD.log"
echo ""
echo "✅ Setup complete. Optional settings in .env (see .env.example):"
echo "   - DISCORD_BOT_TOKEN and DISCORD_USER_ID: nightly alerts as a private Discord DM"
echo "   - GOOGLE_CLOUD_PROJECT or GEMINI_API_KEY: written explanations for 'suggest --llm'"
