# ═══════════════════════════════════════════════════════════════════════
# PulseFabric — Production Makefile
# ═══════════════════════════════════════════════════════════════════════
#
# Targets:
#   all           Build MPI binary + install Python package (default)
#   mpi           Compile mpi_fabric_check
#   python        Install Python package in editable mode
#   install       Full install (mpi + python)
#   clean         Remove build artifacts
#   uninstall     Uninstall Python package + clean
#   test          Run basic sanity checks
#   lint          Run Python linter (ruff)
#   format        Auto-format Python code (ruff)
#   dist          Build sdist + wheel
#   help          Show this help
#
# Configuration (override on command line):
#   make mpi MPICC=mpicc-custom CFLAGS="-O3 -march=native"
#   make python PIP_FLAGS="--user"
# ═══════════════════════════════════════════════════════════════════════

.PHONY: all mpi python install clean uninstall test lint format dist help

# ── Toolchain ────────────────────────────────────────────────────────
MPICC       ?= mpicc
PYTHON      ?= python3
PIP         ?= $(PYTHON) -m pip

# ── Flags ────────────────────────────────────────────────────────────
CFLAGS      ?= -O2 -Wall -Wextra -Wpedantic
LDFLAGS     ?=
LDLIBS      ?= -lm
PIP_FLAGS   ?=

# ── Paths ────────────────────────────────────────────────────────────
PREFIX      ?= /usr/local
BINDIR      ?= $(PREFIX)/bin
SRCDIR      := .
MPI_SRC     := $(SRCDIR)/mpi_fabric_check.c
MPI_BIN     := $(SRCDIR)/mpi_fabric_check

# ═══════════════════════════════════════════════════════════════════════
# Default target
# ═══════════════════════════════════════════════════════════════════════

all: mpi python

# ═══════════════════════════════════════════════════════════════════════
# MPI binary
# ═══════════════════════════════════════════════════════════════════════

mpi: $(MPI_BIN)

$(MPI_BIN): $(MPI_SRC)
	@echo "══════════════════════════════════════════════════════"
	@echo "  Compiling MPI fabric benchmark"
	@echo "  CC      = $(MPICC)"
	@echo "  CFLAGS  = $(CFLAGS)"
	@echo "══════════════════════════════════════════════════════"
	$(MPICC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)
	@echo "  → $(MPI_BIN) built successfully"

# ═══════════════════════════════════════════════════════════════════════
# Python package
# ═══════════════════════════════════════════════════════════════════════

python:
	@echo "══════════════════════════════════════════════════════"
	@echo "  Installing Python package (editable)"
	@echo "  PYTHON  = $(PYTHON)"
	@echo "══════════════════════════════════════════════════════"
	$(PIP) install --editable . $(PIP_FLAGS)
	@echo "  → pulsefabric installed"

# ═══════════════════════════════════════════════════════════════════════
# Full install (system-wide / prefix)
# ═══════════════════════════════════════════════════════════════════════

install: mpi python
	@echo "══════════════════════════════════════════════════════"
	@echo "  Installing MPI binary → $(BINDIR)"
	@echo "══════════════════════════════════════════════════════"
	install -d $(DESTDIR)$(BINDIR)
	install -m 755 $(MPI_BIN) $(DESTDIR)$(BINDIR)/mpi_fabric_check
	@echo "  → Full installation complete"

# ═══════════════════════════════════════════════════════════════════════
# Distribution (sdist + wheel)
# ═══════════════════════════════════════════════════════════════════════

dist: mpi
	@echo "══════════════════════════════════════════════════════"
	@echo "  Building sdist + wheel"
	@echo "══════════════════════════════════════════════════════"
	$(PYTHON) -m build
	@echo "  → Packages in dist/"

# ═══════════════════════════════════════════════════════════════════════
# Quality
# ═══════════════════════════════════════════════════════════════════════

lint:
	@echo "  Running ruff check …"
	$(PYTHON) -m ruff check pulsefabric/

format:
	@echo "  Running ruff format …"
	$(PYTHON) -m ruff format pulsefabric/

test:
	@echo "══════════════════════════════════════════════════════"
	@echo "  Sanity checks"
	@echo "══════════════════════════════════════════════════════"
	@test -x $(MPI_BIN) && echo "  ✓ MPI binary exists and is executable" \
	    || echo "  ✗ MPI binary missing — run 'make mpi'"
	@$(PYTHON) -c "import pulsefabric; print('  ✓ pulsefabric importable')" 2>/dev/null \
	    || echo "  ✗ pulsefabric not importable — run 'make python'"
	@$(PYTHON) -c "from pulsefabric.cli import main; print('  ✓ CLI entry point OK')" 2>/dev/null \
	    || echo "  ✗ CLI entry point broken"

# ═══════════════════════════════════════════════════════════════════════
# Clean / Uninstall
# ═══════════════════════════════════════════════════════════════════════

clean:
	@echo "  Cleaning build artifacts …"
	rm -f $(MPI_BIN)
	rm -rf build/ dist/ *.egg-info pulsefabric.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete 2>/dev/null || true
	@echo "  → Clean"

uninstall: clean
	@echo "  Uninstalling Python package …"
	$(PIP) uninstall -y pulsefabric 2>/dev/null || true
	@echo "  → Uninstalled"

# ═══════════════════════════════════════════════════════════════════════
# Help
# ═══════════════════════════════════════════════════════════════════════

help:
	@echo ""
	@echo "PulseFabric Build System"
	@echo "════════════════════════"
	@echo ""
	@echo "  make              Build MPI binary + install Python package"
	@echo "  make mpi          Compile mpi_fabric_check only"
	@echo "  make python       Install Python package (editable) only"
	@echo "  make install      Full install (binary → $(BINDIR), Python pkg)"
	@echo "  make dist         Build sdist + wheel"
	@echo "  make test         Run sanity checks"
	@echo "  make lint         Lint Python code with ruff"
	@echo "  make format       Format Python code with ruff"
	@echo "  make clean        Remove build artifacts"
	@echo "  make uninstall    Uninstall Python package + clean"
	@echo ""
	@echo "Configuration variables:"
	@echo "  MPICC=$(MPICC)  PYTHON=$(PYTHON)"
	@echo "  CFLAGS=$(CFLAGS)"
	@echo "  PREFIX=$(PREFIX)  BINDIR=$(BINDIR)"
	@echo "  PIP_FLAGS=$(PIP_FLAGS)"
	@echo ""
