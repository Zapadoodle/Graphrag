from calculator import add, Calculator
from utils import format_result


def main():
    total = add(2, 3)
    print(format_result(total))
    calc = Calculator()
    print(format_result(calc.run(4, 5)))


if __name__ == "__main__":
    main()
