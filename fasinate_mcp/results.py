"""The copies of a run's results in the launch folder, written so that nothing
the agent put there can send them elsewhere.

The box can write anywhere in the launch folder (/work), and the server
writes there on the host, as the user. So below the launch folder itself,
which the box can't replace, nothing is trusted: each folder on the way to
<results_dir>/<run_id>/ is made and opened without following a symlink
(O_NOFOLLOW, relative to the folder above it, so that it can't be swapped
between a check and its use), and each file is written to a new name of its
own (O_EXCL), then renamed over the one it replaces, which replaces a
symlink there instead of writing through it.
"""

import errno
import os
import secrets
import stat

# Opening a folder: never through a symlink, and not inherited by children
_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
# Making a file: a new one, not through a symlink
_NEW_FILE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_CHUNK = 1 << 20


class ResultsError(Exception):
    pass


class Folder(object):
    """A folder below the launch folder, opened for writing into, as a
    context manager."""

    def __init__(self, launch_dir, parts):
        self.path = os.path.join(launch_dir, *parts)
        self.fd = os.open(launch_dir, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0))
        try:
            for number, part in enumerate(parts, 1):
                if part in ("", ".", "..") or os.sep in part:
                    raise ResultsError("%r isn't a name of a folder" % part)
                try:
                    os.mkdir(part, 0o755, dir_fd=self.fd)
                except FileExistsError:
                    pass
                try:
                    below = os.open(part, _FOLDER, dir_fd=self.fd)
                except OSError as error:
                    if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
                        raise ResultsError(
                            "%s is there and isn't a folder (it's a symlink or a file), so "
                            "nothing was copied into it; remove it, and ask again"
                            % os.path.join(launch_dir, *parts[:number]))
                    raise
                os.close(self.fd)
                self.fd = below
        except BaseException:
            os.close(self.fd)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        os.close(self.fd)
        return False

    def current(self, name, source):
        """Whether name here is a file as new as source, and as big."""
        try:
            found = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
            original = os.stat(source)
        except OSError:
            return False
        return (stat.S_ISREG(found.st_mode) and found.st_size == original.st_size
                and found.st_mtime >= original.st_mtime)

    def write(self, name, data=None, source=None):
        """Write name here: the bytes data, or a copy of the file source."""
        if os.sep in name or name in ("", ".", ".."):
            raise ResultsError("%r isn't a name of a file" % name)
        partial = ".%s.%s.partial" % (name, secrets.token_hex(8))
        handle = os.open(partial, _NEW_FILE, 0o644, dir_fd=self.fd)
        try:
            with os.fdopen(handle, "wb") as stream:
                if source is None:
                    stream.write(data)
                else:
                    with open(source, "rb") as original:
                        while True:
                            chunk = original.read(_CHUNK)
                            if not chunk:
                                break
                            stream.write(chunk)
            os.replace(partial, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
        except BaseException:
            try:
                os.unlink(partial, dir_fd=self.fd)
            except OSError:
                pass
            raise
