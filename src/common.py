import json
from pathlib import Path

FEATURES = ["open_tasks", "estimated_hours", "logged_hours", "days_left", "blocked_tasks",
            "scope_changes", "team_size", "past_delay_rate"]
LABEL = "late"


def save_json(path, data):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
