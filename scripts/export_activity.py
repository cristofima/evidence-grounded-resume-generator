"""Export your own commits, merged pull requests and the issues they link, one file per repository.

    uv run python scripts/export_activity.py --root C:/work --since 2026-01-01 --with-prs --gh-user my-login

Repositories can sit in different folders: repeat `--repo`, add `--root`, or run again into the same `--out-dir` with
`--keep-existing` to collect in stages (docs/end-to-end.md, "Several folders and stages").

See evidence_grounded_resume_generator.collection.export for the details. Review the files before sharing; the
alias map written next to them must stay private.
"""

from __future__ import annotations

import sys

from evidence_grounded_resume_generator.collection.export import main

if __name__ == "__main__":
    sys.exit(main())
