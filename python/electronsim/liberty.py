"""Read and write Liberty timing libraries, preserving group order and numeric precision.

A Group contains attributes, calls (such as index_1 and values), and nested
groups. Repeated timing groups, conditional power arcs and unknown fields
stay in their original order. Quoted strings retain their original spelling.
"""
from dataclasses import dataclass, field
from pathlib import Path
import re


@dataclass
class Attribute:
    name: str
    value: str


@dataclass
class Call:
    name: str
    args: list[str]


def unquote(value):
    return value[1:-1] if value.startswith('"') and value.endswith('"') else value


@dataclass
class Group:
    name: str
    args: list[str]
    items: list = field(default_factory=list)
    preamble: str = ""

    @property
    def label(self):
        return unquote(self.args[0]) if self.args else ""

    def groups(self, name):
        return [v for v in self.items if isinstance(v, Group) and v.name == name]

    def group(self, name, label):
        return next(v for v in self.groups(name) if v.label == label)

    def attr(self, name, default=None):
        return next((unquote(v.value) for v in self.items
                     if isinstance(v, Attribute) and v.name == name), default)

    def set_attr(self, name, value):
        """Set a simple attribute. Include quotes in value for literal strings."""
        for item in self.items:
            if isinstance(item, Attribute) and item.name == name:
                item.value = str(value)
                return
        self.items.append(Attribute(name, str(value)))

    def call(self, name):
        return next(v for v in self.items if isinstance(v, Call) and v.name == name)

    def rows(self, name="values"):
        """Return rows of a numeric table or index, in the library's units."""
        return [[float(x) for x in unquote(arg).split(",")] for arg in self.call(name).args]

    def set_rows(self, rows, name="values"):
        self.call(name).args = ['"' + ", ".join(format(x, ".12g") for x in row) + '"' for row in rows]


# Keep comments and backslash-newlines out of the grammar. A quoted string
# takes priority over punctuation inside it (boolean expressions, bus names).
_TOKEN = re.compile(r'/\*.*?\*/|//[^\n]*|\\\r?\n|\s+|"(?:\\.|[^"\\])*"|[{}():;,]|[^\s{}():;,"\\/]+|/', re.S)
_PREAMBLE = re.compile(r'(?:\s+|/\*.*?\*/|//[^\n]*(?:\n|$))*', re.S)


def loads(source):
    """Parse a single library. Malformed input raises ValueError with a line number."""
    start = _PREAMBLE.match(source).end()
    def tokens():
        pos = start
        while pos < len(source):
            m = _TOKEN.match(source, pos)
            if not m:
                raise ValueError(f"invalid Liberty token at line {source.count(chr(10), 0, pos)+1}")
            token = m[0]
            if not (token.isspace() or token.startswith(("/*", "//", "\\"))):
                yield token, pos
            pos = m.end()
        yield None, pos

    stream = tokens()
    tok, offset = next(stream)

    def fail(message):
        raise ValueError(f"{message} at line {source.count(chr(10), 0, offset)+1}")

    def take():
        nonlocal tok, offset
        old = tok
        if old is None:
            fail("unexpected end of library")
        tok, offset = next(stream)
        return old

    def value(ends):
        parts = []
        while tok not in ends:
            if tok in (None, ";", "}", "{", "(", ")", ":"):
                fail("incomplete Liberty value")
            parts.append(take())
        if not parts:
            fail("missing Liberty value")
        return " ".join(parts)

    def statement():
        name = take()
        if tok == ":":
            take()
            val = value({";"})
            take()
            return Attribute(name, val)
        if tok != "(":
            fail("expected ':' or '('")
        take()
        args = []
        if tok != ")":
            args.append(value({",", ")"}))
            while tok == ",":
                take()
                args.append(value({",", ")"}))
        take()
        if tok == ";":
            take()
            return Call(name, args)
        if tok != "{":
            fail("expected group body or ';'")
        take()
        group = Group(name, args)
        while tok != "}":
            group.items.append(statement())
        take()
        return group

    root = statement()
    if tok is not None or not isinstance(root, Group) or root.name != "library":
        fail("expected a single library group")
    root.preamble = source[:start]
    return root


def dumps(library):
    """Serialize a group tree, retaining the source library's license header."""
    lines = []
    def emit(node, level):
        indent = "  "*level
        if isinstance(node, Attribute):
            lines.append(f"{indent}{node.name} : {node.value};")
        elif isinstance(node, Call):
            lines.append(f"{indent}{node.name} ({', '.join(node.args)});")
        else:
            lines.append(f"{indent}{node.name} ({', '.join(node.args)}) {{")
            for item in node.items:
                emit(item, level+1)
            lines.append(indent + "}")
    emit(library, 0)
    return library.preamble + "\n".join(lines) + "\n"


def read(path):
    return loads(Path(path).read_text())


def write(library, path):
    Path(path).write_text(dumps(library))
