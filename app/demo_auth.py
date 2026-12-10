"""Persistent private authentication for the temporary SafeRoute tunnel."""
import os
import secrets
import stat
from pathlib import Path


def demo_auth():
    directory = Path.home() / ".config" / "saferoute"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or not directory.is_dir():
        raise RuntimeError("Invalid SafeRoute credential directory")
    directory.chmod(0o700)
    path = directory / "demo_password"
    created = False
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w") as handle:
            handle.write(secrets.token_urlsafe(24) + "\n")
        created = True
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise RuntimeError("Invalid SafeRoute credential file")
        os.fchmod(handle.fileno(), 0o600)
        password = handle.read().strip()
    if len(password) < 24:
        # Explicit local opt-in for a controlled demo only; never the default.
        marker = directory / "allow_weak_demo_password"
        opted_in = marker.is_file() and not marker.is_symlink() and marker.stat().st_uid == os.getuid()
        if not opted_in or len(password) < 4:
            raise RuntimeError("Invalid saved password; remove the credential file to rotate it")
        print("WARNING: weak demo password enabled. Use only for a controlled demonstration; rotate after use.", flush=True)
    print("Usuario: demo | Contraseña persistente", flush=True)
    if created:
        print("Clave creada:", password, flush=True)
    else:
        print("Se conserva la clave anterior. Consultar en la terminal: cat ~/.config/saferoute/demo_password", flush=True)
    return ("demo", password)
