# CLAUDE.md

This file provides guidance for AI assistants (Claude and others) working in this repository.

## Project Overview

**Repository:** `fokrotsralfs-dev/appbuilder`
**Status:** Early-stage / bootstrapped project

This is the `appbuilder` project. As of the initial commit, the repository contains only a `README.md` placeholder. All conventions below should be followed as the project grows.

## Repository Structure

```
appbuilder/
├── README.md       # Project overview (currently a placeholder)
└── CLAUDE.md       # This file — AI assistant guidance
```

This structure will expand as the project is developed. Update this section whenever significant new directories or files are added.

## Development Workflow

### Branches

- `master` — stable, production-ready code
- `claude/<description>-<session-id>` — AI-assisted feature/fix branches (e.g., `claude/claude-md-mlsj5x6n4zhff84r-ut5Ci`)

All AI-assisted development work happens on `claude/` prefixed branches. Never push directly to `master` without a reviewed pull request.

### Git Conventions

- Commit messages should be clear and imperative: `Add login page`, `Fix auth token expiry`, `Refactor user model`
- Keep commits focused; one logical change per commit
- Always push with upstream tracking: `git push -u origin <branch-name>`
- Branch names for AI sessions must start with `claude/` and end with the session ID

### Pull Requests

- Open a PR from your `claude/` branch into `master`
- Include a summary of what changed and why
- Ensure tests pass before merging (once a test suite exists)

## Key Conventions

### Code Style

Conventions will be established as the tech stack is decided. Update this section once a language/framework is chosen. Common expectations:

- Consistent indentation (spaces vs. tabs should be decided project-wide)
- Meaningful variable and function names
- No dead code committed to `master`

### File Organization

- Keep source code under a `src/` directory
- Tests live alongside source or in a top-level `tests/` / `__tests__/` directory
- Configuration files live at the project root

### Environment & Secrets

- Never commit secrets, API keys, or credentials
- Use `.env` files for local environment variables (add `.env` to `.gitignore`)
- Document required environment variables in `README.md`

## Commands

Once the project has a build system or runtime, document the key commands here. For example:

```bash
# Install dependencies
<install command>

# Run development server
<dev command>

# Run tests
<test command>

# Build for production
<build command>

# Lint
<lint command>
```

Update this section as the project's toolchain is established.

## Notes for AI Assistants

- This repository is in its initial state. When adding features, establish consistent patterns from the start.
- Always read existing files before modifying them.
- Avoid over-engineering; implement only what is asked.
- Update `CLAUDE.md` and `README.md` whenever the project structure, tech stack, or workflows change significantly.
- Do not commit `.env` files, build artifacts, or dependency directories (e.g., `node_modules/`, `venv/`).
- When uncertain about conventions, check existing code for patterns before introducing new ones.
