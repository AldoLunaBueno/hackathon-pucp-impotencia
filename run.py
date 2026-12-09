#!/usr/bin/env python3
"""Script multiplataforma para instalar y levantar PachaQaway localmente."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
MARKER = VENV_DIR / ".installed"
REQUIREMENTS = ROOT / "requirements.txt"
WEB_DIR = ROOT / "app" / "web"
WEB_DIST = WEB_DIR / "dist"
WEB_ENTRY = WEB_DIST / "index.html"
SERVER_SCRIPT = ROOT / "app" / "server.py"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> None:
    print(f"\n> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def setup_python() -> Path:
    py = venv_python()
    if not py.exists():
        print(f"Creando entorno virtual en {VENV_DIR}...")
        run_cmd([sys.executable, "-m", "venv", str(VENV_DIR)])

    needs_install = (
        not MARKER.exists()
        or REQUIREMENTS.stat().st_mtime > MARKER.stat().st_mtime
    )
    if needs_install:
        print("Instalando dependencias Python (PyTorch CPU)...")
        run_cmd([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        run_cmd([
            str(py), "-m", "pip", "install",
            "-r", str(REQUIREMENTS),
            "--extra-index-url", TORCH_CPU_INDEX,
        ])
        MARKER.touch()

    return py


def build_web(force: bool = False) -> None:
    if force and WEB_DIST.exists():
        shutil.rmtree(WEB_DIST)

    if WEB_ENTRY.exists():
        return

    npm = shutil.which("npm")
    if not npm:
        sys.exit("Error: 'npm' no está instalado o no está en el PATH.")

    print(f"Compilando frontend en {WEB_DIR}...")
    run_cmd([npm, "install"], cwd=WEB_DIR)
    run_cmd([npm, "run", "build"], cwd=WEB_DIR)


def clean() -> None:
    for path in (VENV_DIR, WEB_DIST):
        if path.exists():
            print(f"Eliminando {path}...")
            shutil.rmtree(path)
    print("Limpieza completada.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Levanta PachaQaway localmente.")
    parser.add_argument("--port", default="8000", help="Puerto del servidor (default: 8000)")
    parser.add_argument("--device", default="cpu", help="Dispositivo PyTorch (default: cpu)")
    parser.add_argument("--rebuild-web", action="store_true", help="Fuerza recompilar app/web/dist")
    parser.add_argument("--clean", action="store_true", help="Elimina .venv y app/web/dist y sale")
    args = parser.parse_args()

    if args.clean:
        clean()
        return

    py = setup_python()
    build_web(force=args.rebuild_web)

    print(f"\nIniciando PachaQaway en http://localhost:{args.port} (device={args.device})...")
    try:
        run_cmd([
            str(py), str(SERVER_SCRIPT),
            "--port", str(args.port),
            "--device", args.device,
        ])
    except KeyboardInterrupt:
        print("\nServidor detenido.")


if __name__ == "__main__":
    main()