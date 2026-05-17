### API methods
POST `/api/submit_order` - Submit a market order Executed at the current market price
direction: 'B' Buy or 'S' Sell
secid: Security code ('SBER', 'LKOH', ...)
quantity: Number of shares (integer)
bot: Portfolio/bot name (string)

GET `/api/trades/<portfolio>` Get your trades for today for the specified portfolio
portfolio - portfolio name (in URL)

GET `/api/positions/<portfolio>` Get your open positions for the specified portfolio
portfolio - portfolio name (in URL)

Sample code

```python
import requests

url = "https://arenago.ru/api/submit_order"
payload = {
    "direction": "B",  # "B" for Buy, "S" for Sell
    "secid": "SBER",   # Stock ticker
    "quantity": 10,    # Number of shares
    "bot": "MyTradingBot"  # Your bot's name
}
headers = {
    "Content-Type": "application/json",
    "Authorization": "your_token"
}

response = requests.post(url, json=payload, headers=headers)
print(response.json())
```

successful response 
```json
{
    "success": true,
    "message": "Trade submitted successfully",
    "order_value": 1269.4,
    "price": 126.94,
    "quantity": 1,
    "remaining_cash": 429371.46
}
```

Error response

```json
{"error": "ERROR: MARKET CLOSED"} - Торговля: 00:00 - 23:50 MSK
{"error": "ERROR: NOT VALID SECID"} - Инструмент недоступен
{"error": "ERROR: INSUFFICIENT CASH"} - Недостаточно средств
{"error": "ERROR: BOT {bot_name} HAS REACHED DAILY TRADE LIMIT"} - Лимит 1000 сделок в день
```
