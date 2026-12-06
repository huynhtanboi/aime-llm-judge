"""Cloud experiment launcher: plans by default, submits only with --submit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from zma.cloud import main
if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
