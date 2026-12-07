def add(a, b):
    """Add two numbers."""
    return a + b


def multiply(a, b):
    return a * b


class BaseCalculator:
    def run(self, a, b):
        return add(a, b)


class Calculator(BaseCalculator):
    def scaled(self, a, b, k):
        return multiply(add(a, b), k)
