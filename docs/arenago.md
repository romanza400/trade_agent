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



---
```shell
curl -X GET "https://arenago.ru/api/bots" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a"
[{"cash_balance":1000000.0,"name":"YA_week"}]
curl -X GET "https://arenago.ru/api/positions/YA_week" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a"
[]
curl -X GET "https://arenago.ru/api/trades/YA_week" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a"
[]
curl -X POST "https://arenago.ru/api/submit_order" \
     -H "Content-Type: application/json" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a" \
     -d '{
         "direction": "B",
         "secid": "SBER",
         "quantity": 10,
         "bot": "YA_week"
     }'
{"error":"ERROR: \u0410\u041a\u0426\u0418\u0418 MARKET CLOSED"}
curl -X POST "https://arenago.ru/api/submit_order" \
     -H "Content-Type: application/json" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a" \
     -d '{
         "direction": "B",
         "secid": "SBER",
         "quantity": 10,
         "bot": "YA_week"
     }'
{"commission":1.62,"message":"Trade submitted successfully","order_value":3234.4,"price":323.44,"quantity":10,"remaining_cash":996763.98,"success":true}
curl -X GET "https://arenago.ru/api/positions/YA_week" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a"
[{"average_price":323.44,"bot":"YA_week","direction":"B","id":11332,"nickname":"romalevints","position":10,"secid":"SBER","updatedate":"2026-05-17","updatetime":"08:30:09.899078"}]
curl -X GET "https://arenago.ru/api/trades/YA_week" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a"
[{"bot":"YA_week","direction":"B","id":53050,"nickname":"romalevints","price":323.44,"quantity":10,"secid":"SBER","tradedate":"2026-05-17","tradetime":"08:30:10.011015"}]
☁  ~
☁  ~
curl -X GET "https://arenago.ru/api/positions/YA_week" \
     -H "Authorization: 6f5c14bc79aa8c8e4b3328592b3f6e6f0543e4ece9da0ac445fc0d766c0b9d8a"
[{"average_price":323.44,"bot":"YA_week","direction":"B","id":11332,"nickname":"romalevints","position":10,"secid":"SBER","updatedate":"2026-05-17","updatetime":"08:30:09.899078"}]

```