
CONTRACT = {
    "reasoning": {
        "type": "string",
        "required": True,
        "description": "One sentence explaining the classification."
    },
    "customer_name": {
        "type": "string_or_null",
        "required": True
    },
    "product": {
        "type": "string_or_null",
        "required": True
    },
    "issue_type": {
        "type": "string",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "required": True,
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean",
        "required": True
    },
    "amount_inr": {
        "type": "number_or_null",
        "required": True
    }
}
