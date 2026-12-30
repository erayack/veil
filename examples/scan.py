"""Run from the repository root with python -m examples.scan after make model."""
from veil import load_scanner


if __name__ == "__main__":
    scan = load_scanner()
    # Synthetic input only. Print offsets rather than the matched bytes.
    print(scan('🔑 DB_PASSWORD="Cedar42!River"'))
