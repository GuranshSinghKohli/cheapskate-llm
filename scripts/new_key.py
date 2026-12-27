"""Create a gateway API key: uv run python scripts/new_key.py"""

from cheapskate.auth import generate_key, hash_key

if __name__ == "__main__":
    key = generate_key()
    print(f"Key (give this to the client, it is not stored anywhere):\n  {key}\n")
    print(f'Hash (add this to a tenant in config/gateway.yaml):\n  "{hash_key(key)}"')
