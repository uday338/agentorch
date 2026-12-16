import sys


def forecast(city: str) -> str:
    return f"Sunny in {city}"


if __name__ == "__main__":
    print(forecast(sys.argv[1] if len(sys.argv) > 1 else "London"))
