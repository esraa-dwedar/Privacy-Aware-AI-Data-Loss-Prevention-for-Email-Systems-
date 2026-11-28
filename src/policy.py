
LEVELS = ["Public", "Internal", "Confidential", "Restricted"]
BASE_ACTION = {"Public": "Allow", "Internal": "Allow (logged)", "Confidential": "Warn", "Restricted": "Mask"}
EXTERNAL_ACTION = {"Public": "Allow", "Internal": "Warn", "Confidential": "Mask", "Restricted": "Block"}

def raise_level(level, steps=1):
    return LEVELS[min(LEVELS.index(level) + steps, len(LEVELS) - 1)]

def decide_action(levels, is_external, n_categories=1, low_confidence=False):
    """levels: sensitivity levels reported by each detector (highest wins)."""
    level = max(levels, key=LEVELS.index) if levels else "Public"
    if level != "Public" and n_categories > 1:
        level = raise_level(level)
    action = (EXTERNAL_ACTION if is_external else BASE_ACTION)[level]
    if low_confidence and action.startswith("Allow"):
        action = "Warn"
    return level, action
