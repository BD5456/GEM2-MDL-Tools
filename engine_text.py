"""Lossless command spans for GEM engine text; never classify commented syntax."""
import re


_TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|[{}()]|[^\s{}();"]+')


def code_mask(text, *, strings=False):
    """Mark live characters, retaining quoted values only when requested."""
    mask = bytearray(b'\x01') * len(text)
    index = 0
    while index < len(text):
        start = index
        if text[index] == '"':
            index += 1
            while index < len(text):
                if text[index] == '\\':
                    index += 2
                elif text[index] == '"':
                    index += 1
                    break
                else:
                    index += 1
            else:
                raise ValueError('Unclosed quoted string in engine text')
            if not strings:
                mask[start:index] = b'\x00' * (index - start)
            continue
        if text[index] == ';' or text.startswith('//', index):
            while index < len(text) and text[index] not in '\r\n':
                index += 1
        elif text.startswith('/*', index):
            finish = text.find('*/', index + 2)
            if finish < 0:
                raise ValueError('Unclosed block comment in engine text')
            index = finish + 2
        else:
            index += 1
            continue
        mask[start:index] = b'\x00' * (index - start)
    return mask


def live_matches(pattern, text, flags=0, *, start=0, end=None):
    """Regex matches whose opening character is neither a comment nor a string.

    Captured quoted values and their exact offsets are retained for surgical
    edits. Callers must start the pattern at a live command/header, not inside
    the quoted argument they intend to capture.
    """
    expression = re.compile(pattern, flags)
    mask = code_mask(text)
    return [match for match in expression.finditer(text, start, len(text) if end is None else end)
            if match.start() < len(mask) and mask[match.start()]]


def live_search(pattern, text, flags=0):
    matches = live_matches(pattern, text, flags)
    return matches[0] if matches else None


def blocks(text):
    """Parse braces/define calls with exact source offsets for surgical edits."""
    mask = code_mask(text, strings=True)
    code = ''.join(char if mask[index] else ('\n' if char == '\n' else ' ')
                   for index, char in enumerate(text))
    roots, stack = [], []
    previous = 0
    for match in _TOKENS.finditer(code):
        if code[previous:match.start()].strip().lstrip('\ufeff'):
            raise ValueError('Invalid engine text at character %d' % previous)
        previous = match.end()
        token = match.group()
        if token in ('{', '('):
            node = {'values': [], 'children': [], 'start': match.start(),
                    'end': None, 'close': '}' if token == '{' else ')'}
            (stack[-1]['children'] if stack else roots).append(node)
            stack.append(node)
        elif token in ('}', ')'):
            if not stack or stack[-1]['close'] != token:
                raise ValueError('Unbalanced engine text at character %d' % match.start())
            stack.pop()['end'] = match.end()
        elif stack:
            value = token[1:-1] if token.startswith('"') else token
            stack[-1]['values'].append((value, match.start(), match.end()))
    if stack or code[previous:].strip().lstrip('\ufeff'):
        raise ValueError('Unclosed or invalid engine text')
    return roots


def command(node):
    return node['values'][0][0].casefold() if node['values'] else ''


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node['children'])


def matching_brace(text, start):
    if start < 0 or start >= len(text) or text[start] != '{':
        return -1
    mask = code_mask(text)
    if not mask[start]:
        return -1
    depth = 0
    for index in range(start, len(text)):
        if not mask[index]:
            continue
        if text[index] == '{':
            depth += 1
        elif text[index] == '}':
            depth -= 1
            if depth == 0:
                return index
    return -1
