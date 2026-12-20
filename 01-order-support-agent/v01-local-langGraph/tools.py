from langchain_core.tools import tool


ORDERS = {
    "1001": {
        "status": "Shipped",
        "item": "Laptop",
        "quantity": 1,
        "total_amount": 1200,
        "currency": "USD"
    },
    "1002": {
        "status": "Processing",
        "item": "Headphones",
        "quantity": 2,
        "total_amount": 150,
        "currency": "USD"
    },
    "1003": {
        "status": "Delivered",
        "item": "Keyboard",
        "quantity": 1,
        "total_amount": 80,
        "currency": "USD"
    }
}


@tool
def get_order_status(order_id: str) -> str:
    """Get the current delivery status of an order by its order ID."""

    order = ORDERS.get(order_id)

    if not order:
        return "Order not found"

    return order["status"]


@tool
def get_order_details(order_id: str) -> dict:
    """Get the purchased item, quantity, total amount, and currency
    of an order by its order ID."""

    order = ORDERS.get(order_id)

    if not order:
        return {"error": "Order not found"}

    return {
        "item": order["item"],
        "quantity": order["quantity"],
        "total_amount": order["total_amount"],
        "currency": order["currency"]
    }