# CLAUDE.md — AI Assistant Guide for `appbuilder`

This file provides context, conventions, and workflow guidelines for AI assistants (Claude Code and others) working in this repository.

---

## Project Overview

**Repository:** `fokrotsralfs-dev/appbuilder`
**Status:** Early-stage / bootstrapping
**Description:** The project is named `appbuilder`. As of the initial commit, only a `README.md` placeholder exists. This file will be updated as the codebase grows.

---

## Repository State

| File | Purpose |
|------|---------|
| `README.md` | Project title placeholder (`# appbuilder`) |
| `CLAUDE.md` | This file — AI assistant guide |

No source code, build system, or dependency configuration has been added yet.

---

## Git Workflow

### Branch Naming

- **Main branch:** `master`
- **AI/Claude feature branches:** `claude/<task-slug>-<session-id>`
  - Example: `claude/claude-md-mlsc1bnwfh017bvs-EV98H`
- **Human feature branches:** Use descriptive names, e.g. `feature/add-auth`, `fix/login-bug`

### Standard Workflow

```bash
# Create and switch to a feature branch
git checkout -b <branch-name>

# Stage specific files (avoid git add -A to prevent accidentally staging secrets)
git add <file1> <file2>

# Commit with a descriptive message
git commit -m "Brief imperative description of change"

# Push and set upstream
git push -u origin <branch-name>
```

### Commit Message Conventions

- Use the **imperative mood**: "Add feature X", "Fix bug in Y", "Refactor Z"
- Keep the subject line under 72 characters
- Reference issue numbers when applicable: `Fix #42: handle null user input`
- Do **not** commit secrets, credentials, or `.env` files

### Pull Requests

- PRs should target `master` unless otherwise directed
- Include a summary of what changed and why
- Ensure all CI checks pass before merging

---

## Development Conventions (to be populated as the project grows)

### When a build system / language is chosen, add:

- **Language & runtime version**
- **How to install dependencies** (e.g. `npm install`, `pip install -r requirements.txt`)
- **How to run the project** (e.g. `npm start`, `python main.py`)
- **How to run tests** (e.g. `npm test`, `pytest`)
- **How to lint / format** (e.g. `npm run lint`, `ruff check .`)

### File/Directory Layout (placeholder)

```
appbuilder/
├── CLAUDE.md        # AI assistant guide (this file)
├── README.md        # Project description for humans
└── ...              # Source directories to be added
```

---

## AI Assistant Instructions

### General Rules

1. **Read before modifying.** Always read a file before editing it. Never assume its contents.
2. **Minimal changes.** Only change what is directly requested. Do not refactor, add comments, or clean up surrounding code unless explicitly asked.
3. **No unnecessary files.** Do not create files (docs, READMEs, configs) unless the task explicitly requires them.
4. **No secrets.** Never commit API keys, passwords, tokens, or credentials.
5. **Update this file.** When the project structure or conventions change significantly, update the relevant sections in `CLAUDE.md`.

### Codebase Research

- Use `Glob` for finding files by name pattern before assuming a file exists.
- Use `Grep` to search for symbols, patterns, or usages before making changes.
- Read the full relevant file(s) before editing.

### Testing & Validation

- Run tests after making code changes when a test suite exists.
- Do not mark a task complete if tests are failing.
- If no test suite exists yet, note this and confirm with the user before proceeding.

### Security

- Never introduce command injection, SQL injection, XSS, or other OWASP Top 10 vulnerabilities.
- Validate inputs only at system boundaries (user input, external APIs).
- Do not add defensive validation for impossible internal states.

---

## Notes for Future Updates

When this project gains a technology stack, update this file to include:

- Language/framework specifics
- Dependency management commands
- Test runner commands and coverage thresholds
- Linting and formatting tools and commands
- Environment variable requirements (names only, never values)
- Deployment process overview
- Any project-specific architectural decisions or patterns

---

*Last updated: 2026-02-18. Update this file whenever the project structure or conventions change.*
