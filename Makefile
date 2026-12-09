VENV      ?= .venv
WEB_DIR   := app/web
WEB_DIST  := $(WEB_DIR)/dist
WEB_ENTRY := $(WEB_DIST)/index.html
PORT      ?= 8000
DEVICE    ?= cpu

# Detección de SO y shell activo (cmd.exe vs sh/Git Bash vs Linux)
ifeq ($(OS),Windows_NT)
  PYTHON_SYS ?= python
  VENV_PY    := $(VENV)/Scripts/python.exe
  ifeq ($(strip $(shell echo "ok")),ok)
    PYTHON   := $(VENV)/Scripts/python.exe
  else
    PYTHON   := $(VENV)\Scripts\python.exe
  endif
else
  PYTHON_SYS ?= python3
  VENV_PY    := $(VENV)/bin/python
  PYTHON     := $(VENV)/bin/python
endif

.PHONY: up run setup-py build-web rebuild-web clean help

up: $(VENV)/.installed $(WEB_ENTRY)
	@echo Iniciando PachaQaway en http://localhost:$(PORT) - device=$(DEVICE)
	$(PYTHON) app/server.py --port $(PORT) --device $(DEVICE)

$(VENV_PY):
	@echo Creando entorno virtual en $(VENV)...
	$(PYTHON_SYS) -m venv $(VENV)

$(VENV)/.installed: requirements.txt | $(VENV_PY)
	@echo Instalando dependencias Python - PyTorch CPU...
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -c "from pathlib import Path; Path('$(VENV)/.installed').touch()"

$(WEB_ENTRY):
	@echo Compilando frontend en $(WEB_DIR)...
	npm --prefix $(WEB_DIR) install
	npm --prefix $(WEB_DIR) run build

setup-py: $(VENV)/.installed

build-web: $(WEB_ENTRY)

rebuild-web:
	$(PYTHON_SYS) -c "import shutil; shutil.rmtree('$(WEB_DIST)', ignore_errors=True)"
	$(MAKE) build-web

run:
	$(PYTHON) app/server.py --port $(PORT) --device $(DEVICE)

clean:
	$(PYTHON_SYS) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('$(VENV)', '$(WEB_DIST)')]"

help:
	@echo Comandos disponibles:
	@echo - make: instala lo que falte y levanta el servidor
	@echo - make run: levanta solo el servidor Python
	@echo - make rebuild-web: fuerza la recompilacion del frontend
	@echo - make clean: elimina .venv y app/web/dist