"""Command-position checks for the shell tool and Sandbox auto-review."""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from dataclasses import dataclass, field
from pathlib import PureWindowsPath

_OPERATORS = re.compile(r"&>>|&>|<<<|<<-|<<|>>|<>|>&|<&|>\||&&|\|\||\|&|[<>;&|\n()]")
_ANSI_QUOTED = re.compile(r"\$'((?:\\.|[^'\\])*)'", re.DOTALL)
_ANSI_ESCAPE = re.compile(
    r"""\\([0-7]{1,3}|x[0-9a-fA-F]{1,2}|u[0-9a-fA-F]{1,4}"""
    r"""|U[0-9a-fA-F]{1,8}|c[ -~]|[abefEnrtv\\'"?])"""
)
_ANSI_CHARACTERS = {
    "a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f",
    "n": "\n", "r": "\r", "t": "\t", "v": "\v",
}
_ASSIGNMENT = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*\+?=")
_FORK_BOMB = re.compile(r":\(\)\s*\{.*\};\s*:", re.DOTALL)
_DISK = re.compile(r"^/dev/(?:sd|nvme|vd|hd|disk|xvd|mmcblk|mapper/|dm-|md\d|loop\d)")
_INTERNAL_STATE = ("history.jsonl", ".dream_cursor")
_SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash", "fish"})
_SHELL_KEYWORDS = frozenset({"!", "if", "then", "else", "elif", "while", "until", "do", "{", "}"})
_WRAPPER_OPTIONS_WITH_VALUE = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "--user", "--group",
             "--host", "--prompt", "--close-from", "--chdir", "--chroot", "--command-timeout"},
    "doas": {"-a", "-u", "-C"},
    "env": {"-u", "-C", "--unset", "--chdir"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-k", "-s", "--kill-after", "--signal"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "ionice": {"-c", "-n", "-p", "-P", "-u", "--class", "--classdata", "--pid",
               "--pgid", "--uid"},
}
_WRAPPERS = frozenset(_WRAPPER_OPTIONS_WITH_VALUE) | {
    "command", "builtin", "exec", "nohup", "time", "setsid",
}
_POWER_ACTIONS = frozenset({"poweroff", "reboot", "halt", "kexec"})
_DESTRUCTIVE_REASONS = {
    "rm": "delete files or directories",
    "del": "delete files or directories",
    "rmdir": "delete files or directories",
    "dd": "overwrite local files",
}
_MAX_SHELL_DEPTH = 32


@dataclass
class _Command:
    words: list[str] = field(default_factory=list)
    writes: list[str] = field(default_factory=list)
    nested: list[list[_Command]] = field(default_factory=list)
    changes_cwd: bool = True


def _decode_ansi_escape(match: re.Match[str]) -> str:
    escape = match[1]
    if escape[0] in "01234567":
        return chr(int(escape, 8) & 0xff)
    if escape[0] in "xuU":
        return chr(int(escape[1:], 16))
    if escape[0] == "c":
        return "\x7f" if escape[1] == "?" else chr(ord(escape[1].upper()) & 0x1f)
    return _ANSI_CHARACTERS.get(escape, escape)


class _ShellCommands:
    """Read shell words and redirections without evaluating expansions."""

    def __init__(self, text: str, *, windows: bool):
        self.text = text
        self.pos: int = 0
        self.windows = windows

    def read(self, end: str = "", depth: int = 0) -> list[_Command]:
        if depth > _MAX_SHELL_DEPTH:
            raise ValueError("shell nesting is too deep")
        commands: list[_Command] = []
        command = _Command()
        heredocs: list[tuple[_Command, str, bool, bool]] = []
        while self.pos < len(self.text):
            char = self.text[self.pos]
            if char in " \t\r" or (not self.windows and self.text.startswith("\\\n", self.pos)):
                self.pos += 2 if char == "\\" else 1
                continue
            if char == "#" and end != "`":
                newline = self.text.find("\n", self.pos)
                self.pos = len(self.text) if newline == -1 else newline
                continue
            if end and char == end:
                self.pos += 1
                if heredocs:
                    raise ValueError("missing here document")
                return [*commands, command]
            if not self.windows and self.text.startswith("((", self.pos):
                self.pos += 2
                self.arithmetic(command, depth)
                continue
            operator = _OPERATORS.match(self.text, self.pos)
            if operator is None:
                command.words.append(self.word(command, end, depth))
                continue

            op = operator.group()
            self.pos = operator.end()
            if op[0] in "<>" or op.startswith("&>"):
                # A file descriptor glued to a redirection is not a shell word.
                if (command.words and command.words[-1].isdigit()
                        and operator.start() and self.text[operator.start() - 1].isdigit()
                        and self.text[:operator.start()].endswith(command.words[-1])):
                    command.words.pop()
                while self.pos < len(self.text) and self.text[self.pos] in " \t":
                    self.pos += 1
                if self.pos == len(self.text) or self.text[self.pos] == "\n":
                    raise ValueError("missing redirection target")
                if op in {"<<", "<<-"}:
                    start = self.pos
                    delimiter = self.word(command, end, depth, expand=False)
                    quoted = self.text[start:self.pos] != delimiter
                    heredocs.append((command, delimiter, quoted, op == "<<-"))
                else:
                    # Process substitutions also start a nested command.
                    if self.text[self.pos] == "(" and op in {"<", ">"}:
                        self.pos += 1
                        command.nested.append(self.read(")", depth + 1))
                    elif _OPERATORS.match(self.text, self.pos):
                        raise ValueError("invalid redirection target")
                    else:
                        target = self.word(command, end, depth)
                        if op.startswith((">", "&>", "<>")):
                            command.writes.append(target)
                continue

            if op == "(":
                command.nested.append(self.read(")", depth + 1))
                continue
            pipeline = op in {"|", "|&"}
            if pipeline or op == "&":
                command.changes_cwd = False
            commands.append(command)
            command = _Command(changes_cwd=not pipeline)
            if op == "\n" and heredocs:
                self.read_heredocs(heredocs, depth)
                heredocs.clear()
        if end or heredocs:
            raise ValueError("unterminated shell expression")
        return [*commands, command]

    def word(self, command: _Command, end: str, depth: int, *, expand: bool = True) -> str:
        start = self.pos
        word: list[str] = []
        quote = ""
        while self.pos < len(self.text):
            char = self.text[self.pos]
            if not quote and (char.isspace() or (end and char == end)):
                break
            if not self.windows and not quote and self.text.startswith("$'", self.pos):
                ansi = _ANSI_QUOTED.match(self.text, self.pos)
                if ansi is None:
                    raise ValueError("unterminated ANSI-C quote")
                word.append(_ANSI_ESCAPE.sub(_decode_ansi_escape, ansi[1]).partition("\0")[0])
                self.pos = ansi.end()
                continue
            if (
                (not self.windows and char == "\\" and quote != "'")
                or (self.windows and char in "`^" and quote != "'")
            ):
                self.pos += 1
                if self.pos == len(self.text):
                    raise ValueError("unterminated escape")
                escaped = self.text[self.pos]
                if not self.windows and quote == '"' and escaped not in '$`"\\\n':
                    word.append(char)
                if escaped != "\n":
                    word.append(escaped)
            elif char == quote:
                quote = ""
            elif not quote and char in "'\"":
                quote = char
            elif expand and quote != "'" and self.substitution(command, depth):
                continue
            elif not quote and _OPERATORS.match(self.text, self.pos):
                break
            else:
                word.append(char)
            self.pos += 1
        if quote or self.pos == start:
            raise ValueError("invalid shell word")
        return "".join(word)

    def substitution(self, command: _Command, depth: int) -> bool:
        if not self.windows and self.text.startswith("$((", self.pos):
            self.pos += 3
            self.arithmetic(command, depth + 1)
        elif self.text.startswith("$(", self.pos):
            self.pos += 2
            command.nested.append(self.read(")", depth + 1))
        elif not self.windows and self.text[self.pos] == "`":
            self.pos += 1
            command.nested.append(self.read("`", depth + 1))
        else:
            return False
        return True

    def arithmetic(self, command: _Command, depth: int) -> None:
        if depth > _MAX_SHELL_DEPTH:
            raise ValueError("shell nesting is too deep")
        parens = 0
        while self.pos < len(self.text):
            if parens == 0 and self.text.startswith("))", self.pos):
                self.pos += 2
                return
            if self.substitution(command, depth):
                continue
            char = self.text[self.pos]
            if char == "(":
                parens += 1
            elif char == ")":
                parens -= 1
            self.pos += 2 if char == "\\" else 1
        raise ValueError("unterminated arithmetic")

    def read_heredocs(self, heredocs: list[tuple[_Command, str, bool, bool]], depth: int) -> None:
        for command, delimiter, quoted, strip_tabs in heredocs:
            body_start = self.pos
            while self.pos < len(self.text):
                line_start = self.pos
                newline = self.text.find("\n", line_start)
                self.pos = len(self.text) if newline < 0 else newline + 1
                line = self.text[line_start:self.pos].removesuffix("\n")
                if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                    break
            else:
                raise ValueError("unterminated here document")
            if not quoted:
                body = _ShellCommands(self.text[body_start:line_start], windows=self.windows)
                while body.pos < len(body.text):
                    if body.text[body.pos] == "\\":
                        body.pos += 2
                    elif not body.substitution(command, depth):
                        body.pos += 1


def _executable(word: str) -> str:
    return PureWindowsPath(word).name.lower().removesuffix(".exe").removesuffix(".com")


def _unwrap(words: list[str]) -> tuple[str, list[str]]:
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if word in _SHELL_KEYWORDS or _ASSIGNMENT.match(word):
            continue
        name = _executable(word)
        if name not in _WRAPPERS:
            return name, words[index:]
        options_with_value = _WRAPPER_OPTIONS_WITH_VALUE.get(name, set())
        while index < len(words) and words[index].startswith("-"):
            option = words[index]
            index += 1
            if option == "--":
                break
            if name == "command" and option in {"-v", "-V"}:
                return "", []
            if name == "env" and (
                option.startswith("-S") or option.partition("=")[0] == "--split-string"
            ):
                split = option[2:] if option.startswith("-S") else option.partition("=")[2]
                if option in {"-S", "--split-string"}:
                    if index == len(words):
                        break
                    split = words[index]
                    index += 1
                words = [*shlex.split(split), *words[index:]]
                index = 0
                continue
            if option in options_with_value or (name == "exec" and option == "-a"):
                index += 1
        if name == "timeout":
            index += 1  # Duration precedes the executable.
    return "", []


def _recursive_rm_flags(args: list[str]) -> tuple[bool, bool, list[str]]:
    options = True
    recursive = force = False
    paths: list[str] = []
    for arg in args:
        if options and arg == "--":
            options = False
        elif options and arg.startswith("--"):
            recursive |= arg in {"--recursive", "--no-preserve-root"}
            force |= arg == "--force"
        elif options and arg.startswith("-") and len(arg) > 1:
            recursive |= "r" in arg.lower()
            force |= "f" in arg
        else:
            paths.append(arg)
    return recursive, force, paths


def _shell_path(target: str, cwd: str) -> str:
    home = os.path.expanduser("~")
    for alias in ("~", "$HOME", "${HOME}"):
        if target == alias or target.startswith(alias + "/"):
            target = home + target[len(alias):]
            break
    return posixpath.normpath(posixpath.join(cwd, target))


def _catastrophic_target(target: str, cwd: str) -> bool:
    target = target.rstrip("/")
    if not target or target in {".", ".."}:
        return True
    target = _shell_path(target, cwd)
    while target.endswith(("/*", "/.*")):
        target = target.rsplit("/", 1)[0]
    home = posixpath.normpath(os.path.expanduser("~"))
    return (
        target in {"", "/", "//", home}
        or home.startswith(target + "/")
        or target == PureWindowsPath(target).anchor
    )


def _transfer_destination(args: list[str]) -> str:
    """Find the destination operand of cp or mv, including GNU -t."""
    options = True
    target: str | None = None
    last_operand = ""
    index = 0
    while index < len(args):
        option = args[index]
        index += 1
        if options and option == "--":
            options = False
        elif options and option.startswith("--"):
            key, separator, value = option.partition("=")
            if key in {"--target-directory", "--suffix"}:
                if not separator and index < len(args):
                    value = args[index]
                    index += 1
                if key == "--target-directory":
                    target = value
        elif options and option.startswith("-") and len(option) > 1:
            for offset, flag in enumerate(option[1:], start=1):
                if flag not in {"t", "S"}:
                    continue
                value = option[offset + 1:]
                if not value and index < len(args):
                    value = args[index]
                    index += 1
                if flag == "t":
                    target = value
                break
        else:
            last_operand = option
    return last_operand if target is None else target


def _nested_payload(name: str, args: list[str]) -> str | None:
    if name in _SHELLS:
        index = 0
        while index < len(args):
            arg = args[index]
            index += 1
            if not arg.startswith(("-", "+")) or arg in {"--", "-", "+"}:
                break
            if arg.startswith("--command="):
                return arg.partition("=")[2]
            if re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", arg) or arg == "--command":
                if args[index:index + 1] == ["--"]:
                    index += 1
                return args[index] if index < len(args) else None
            if arg in {"--rcfile", "--init-file"} or re.fullmatch(r"[-+][a-zA-Z]*[oO]", arg):
                index += 1
    if name == "eval":
        return " ".join(args[1:] if args[:1] == ["--"] else args)
    if name == "cmd":
        for index, arg in enumerate(args):
            if arg.lower() in {"/c", "/k"}:
                return " ".join(args[index + 1:])
    if name in {"powershell", "pwsh"}:
        for index, arg in enumerate(args):
            if arg.lower() in {"-c", "-command"}:
                return " ".join(args[index + 1:])
    return None


def _systemctl_action(args: list[str]) -> str:
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg == "--":
            break
        if not arg.startswith("-"):
            return arg.lower()
        if arg in {"-H", "-M", "-t", "--host", "--machine", "--type", "--state", "--property"}:
            index += 1
    return args[index].lower() if index < len(args) else ""


def _check_command(
    text: str, cwd: str | None, depth: int, *, windows: bool,
) -> tuple[bool, str | None]:
    """Return (hard denial, baseline-only executable)."""
    if depth > _MAX_SHELL_DEPTH:
        raise ValueError("shell nesting is too deep")
    if _FORK_BOMB.search(text):
        return True, None
    commands = _ShellCommands(text, windows=windows).read()
    return _check_commands(commands, cwd or os.getcwd(), depth, windows=windows)


def _check_commands(
    commands: list[_Command], cwd: str, depth: int, *, windows: bool,
) -> tuple[bool, str | None]:
    baseline = None
    for command in commands:
        for nested in command.nested:
            hard, nested_baseline = _check_commands(nested, cwd, depth, windows=windows)
            if hard:
                return True, None
            baseline = nested_baseline or baseline
        if any(_DISK.match(path) or path.lower().endswith(_INTERNAL_STATE)
               for path in command.writes):
            return True, None
        name, args = _unwrap(command.words)
        if name in {"shutdown", "reboot", "poweroff", "halt", "mkfs", "diskpart", "format"} or (
            name.startswith("mkfs.")
            or (name == "systemctl" and _systemctl_action(args) in _POWER_ACTIONS)
            or (name in {"init", "telinit"} and any(arg in {"0", "6"} for arg in args))
        ):
            return True, None
        if name == "rm":
            recursive, force, paths = _recursive_rm_flags(args)
            if recursive and any(_catastrophic_target(path, cwd) for path in paths):
                return True, None
            if recursive or force:
                baseline = name
        elif name == "dd":
            outputs = (arg[3:] for arg in args if arg.lower().startswith("of="))
            if any(_DISK.match(path) or path.lower().endswith(_INTERNAL_STATE) for path in outputs):
                return True, None
            if any(arg.lower().startswith("if=") for arg in args):
                baseline = name
        elif name == "del" and any(arg.lower() in {"/f", "/q"} for arg in args):
            baseline = name
        elif name == "rmdir" and any(arg.lower() == "/s" for arg in args):
            baseline = name
        elif name in {"tee", "cp", "mv", "sed"} and args:
            if name in {"cp", "mv"}:
                destinations = [_transfer_destination(args)]
            elif name == "sed":
                destinations = args if any(
                    arg.startswith(("-i", "--in-place")) for arg in args
                ) else []
            else:
                destinations = args
            if any(path.lower().endswith(_INTERNAL_STATE) for path in destinations):
                return True, None
        elif name == "cd" and command.changes_cwd:
            operands = [arg for arg in args if arg not in {"-L", "-P", "--"}]
            if not operands:
                cwd = _shell_path("~", cwd)
            elif len(operands) == 1 and operands[0] != "-":
                cwd = _shell_path(operands[0], cwd)

        if payload := _nested_payload(name, args):
            hard, nested_baseline = _check_command(
                payload, cwd, depth + 1,
                windows=name in {"cmd", "powershell", "pwsh"} or (name == "eval" and windows),
            )
            if hard:
                return True, None
            baseline = nested_baseline or baseline
    return False, baseline


def match_builtin_exec_deny(command: str, *, full_access: bool, cwd: str | None = None) -> str | None:
    """Apply the built-in shell guards to executable words and actual writes."""
    try:
        hard, baseline = _check_command(command, cwd, 0, windows=os.name == "nt")
    except (ValueError, RecursionError):
        return "unrecognized shell syntax"
    if hard or (baseline is not None and not full_access):
        return "built-in exec deny pattern"
    return None


def local_destructive_shell_reason(command: str) -> str | None:
    """Classify bounded destructive shell commands for Strict permission review."""
    try:
        _, baseline = _check_command(command, None, 0, windows=os.name == "nt")
    except (ValueError, RecursionError):
        return None
    return _DESTRUCTIVE_REASONS.get(baseline) if baseline is not None else None
