"""Campus Mart live stock system, served as an MCP server (TODO 4).

The agent starts this file as a subprocess and talks to it over stdio.
Run it by hand only if you want to test it:  python stock_server.py
"""
try:
    from fastmcp import FastMCP            # standalone FastMCP package
except ImportError:                        # fallback: FastMCP inside the official mcp SDK
    from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Campus Mart Stock")

# Stand-in for the live stock system: item -> (price in Rs., quantity, unit)
STOCK = {
    "fresh milk 1l": (280, 42, "carton"),
    "basmati rice 5kg": (1650, 18, "bag"),
    "eggs dozen": (360, 60, "tray"),
    "whole wheat bread": (180, 25, "loaf"),
    "cooking oil 3l": (2450, 9, "bottle"),
    "sugar 1kg": (190, 0, "pack"),
    "bananas": (150, 35, "dozen"),
    "tea 400g": (720, 14, "pack"),
    "chicken breast 1kg": (950, 6, "pack"),
    "orange juice 1l": (320, 0, "carton"),
}


def _find(item: str):
    """Exact match first, then partial match in either direction."""
    key = item.strip().lower()
    if key in STOCK:
        return key
    for name in STOCK:
        if key and (key in name or name in key):
            return name
    return None


@mcp.tool()
def check_stock(item: str) -> str:
    """Check the live price and stock level of a product at Campus Mart.

    Use this for any question about price, availability or how many units
    are in stock. Pass the product name, for example "milk" or "basmati rice".
    """
    name = _find(item)
    if name is None:
        return f"No item matching '{item}' was found in the stock system."
    price, qty, unit = STOCK[name]
    if qty == 0:
        status = "OUT OF STOCK"
    elif qty < 10:
        status = "LOW STOCK"
    else:
        status = "IN STOCK"
    return (f"{name.title()}: price Rs. {price} per {unit}, "
            f"{qty} {unit}(s) available - {status}.")


if __name__ == "__main__":
    mcp.run()  # stdio transport
