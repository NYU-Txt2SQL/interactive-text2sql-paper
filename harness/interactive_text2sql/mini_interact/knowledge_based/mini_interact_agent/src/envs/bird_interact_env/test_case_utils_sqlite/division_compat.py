"""Build a reference-only real-division fallback without rewriting other SQL."""

from sqlglot import exp
from sqlglot.dialects.sqlite import SQLite
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType


def _positioned_number(parser, token):
    literal = parser.expression(exp.Literal, this=token.text, is_string=False)
    literal.meta.update(start=token.start, end=token.end)
    return literal


class _PositionedSQLiteParser(SQLite.Parser):
    PRIMARY_PARSERS = {**SQLite.Parser.PRIMARY_PARSERS, TokenType.NUMBER: _positioned_number}
    NUMERIC_PARSERS = {**SQLite.Parser.NUMERIC_PARSERS, TokenType.NUMBER: _positioned_number}

    def _parse_unary(self):
        start = self._curr.start if self._curr is not None else None
        expression = super()._parse_unary()
        if expression is not None and start is not None and self._prev is not None:
            expression.meta.update(operand_start=start, operand_end=self._prev.end + 1)
        return expression


def real_division_reference(sqls):
    """Return one variant with real-valued divisors, or None.

    Promote integer literals and cast expression divisors to REAL, including
    columns and aggregates. All eligible divisors are promoted together. Only
    SELECT queries are eligible, and unsupported SQL keeps the original evaluator
    behavior. Source edits stop SQL generation from changing unrelated expressions
    such as JSON functions.
    """
    variant = []
    changed = False
    try:
        for sql in sqls:
            trees = _PositionedSQLiteParser(dialect="sqlite").parse(
                SQLite.Tokenizer().tokenize(sql), sql
            )
            if len(trees) != 1 or not isinstance(trees[0], exp.Query):
                return None

            edits = {}
            for division in trees[0].find_all(exp.Div):
                divisor = division.right
                while isinstance(divisor, (exp.Paren, exp.Neg)):
                    divisor = divisor.this
                if (
                    isinstance(divisor, exp.Literal)
                    and divisor.is_int
                    and int(divisor.this) != 0
                    and "end" in divisor.meta
                ):
                    edits[divisor.meta["end"] + 1] = ".0"
                elif not isinstance(divisor, exp.Literal):
                    operand = division.right
                    start = operand.meta.get("operand_start")
                    end = operand.meta.get("operand_end")
                    if start is None or end is None:
                        # Never emit a partially transformed reference.
                        return None
                    edits[start] = "CAST(" + edits.get(start, "")
                    edits[end] = edits.get(end, "") + " AS REAL)"

            for position in sorted(edits, reverse=True):
                sql = sql[:position] + edits[position] + sql[position:]
            changed = changed or bool(edits)
            variant.append(sql)
    except (SqlglotError, ValueError):
        return None

    return variant if changed else None
