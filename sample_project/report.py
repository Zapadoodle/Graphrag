from calculator import add
from utils import format_result


def monthly_report(values):
    total = 0
    for v in values:
        total = add(total, v)
    return format_result(total)
